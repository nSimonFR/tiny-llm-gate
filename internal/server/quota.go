package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"
)

// GET /v0/quota answers in T3 Code's HTTP quota format (HttpQuotaResponse,
// version 1): one account per oauth_chatgpt provider, with its ChatGPT usage
// windows. Unlike /v0/management it needs no key, so a T3 policy, which
// refuses credentials, can name it. It serves percentages and reset times
// only: no token, no email.

// codexUsageURL is ChatGPT's usage endpoint, as Codex CLI reads it.
const codexUsageURL = "https://chatgpt.com/backend-api/wham/usage"

// quotaTTL bounds how often hubs polling the gate reach chatgpt.com.
const quotaTTL = time.Minute

type quotaWindow struct {
	ID          string  `json:"id"`
	Kind        string  `json:"kind"`
	Label       string  `json:"label"`
	UsedPercent float64 `json:"usedPercent"`
	ResetsAt    string  `json:"resetsAt,omitempty"`
}

type quotaAccount struct {
	ID                 string        `json:"id"`
	Label              string        `json:"label"`
	ProviderInstanceID string        `json:"providerInstanceId,omitempty"`
	Windows            []quotaWindow `json:"windows"`
}

type quotaResponse struct {
	Version  int            `json:"version"`
	Accounts []quotaAccount `json:"accounts"`
}

type quotaCache struct {
	mu   sync.Mutex
	at   time.Time
	resp *quotaResponse
}

// codexUsage is the part of ChatGPT's usage answer the windows come from.
type codexUsage struct {
	PlanType  string `json:"plan_type"`
	RateLimit *struct {
		Primary   *codexUsageWindow `json:"primary_window"`
		Secondary *codexUsageWindow `json:"secondary_window"`
	} `json:"rate_limit"`
}

type codexUsageWindow struct {
	UsedPercent        float64 `json:"used_percent"`
	ResetAt            *int64  `json:"reset_at"`
	LimitWindowSeconds *int64  `json:"limit_window_seconds"`
}

func (s *Server) handleQuota(w http.ResponseWriter, r *http.Request) {
	s.quota.mu.Lock()
	defer s.quota.mu.Unlock()
	if s.quota.resp == nil || time.Since(s.quota.at) > quotaTTL {
		s.quota.resp = s.readQuota(r.Context())
		s.quota.at = time.Now()
	}
	writeJSON(w, http.StatusOK, s.quota.resp)
}

// readQuota reads every Codex account. An account whose read fails is left
// out rather than shown at 0 %.
func (s *Server) readQuota(ctx context.Context) *quotaResponse {
	out := &quotaResponse{Version: 1, Accounts: []quotaAccount{}}
	for _, a := range s.managedAccounts() {
		if a.provider != "codex" {
			continue
		}
		usage, err := s.readCodexUsage(ctx, a)
		if err != nil {
			s.logger.Warn("quota: codex usage read failed", "account", a.index, "err", err)
			continue
		}
		label := "ChatGPT"
		if plan := usage.PlanType; plan != "" {
			label += " " + plan
		} else if a.plan != "" {
			label += " " + a.plan
		}
		acct := quotaAccount{
			ID:                 a.index,
			Label:              label,
			ProviderInstanceID: s.cfg.Quota.ProviderInstanceID,
			Windows:            []quotaWindow{},
		}
		if rl := usage.RateLimit; rl != nil {
			acct.Windows = appendCodexWindow(acct.Windows, rl.Primary)
			acct.Windows = appendCodexWindow(acct.Windows, rl.Secondary)
		}
		out.Accounts = append(out.Accounts, acct)
	}
	return out
}

func (s *Server) readCodexUsage(ctx context.Context, a managedAccount) (*codexUsage, error) {
	ctx, cancel := context.WithTimeout(ctx, managementTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, codexUsageURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("OpenAI-Beta", "codex-1")
	req.Header.Set("Originator", "codex_cli_rs")
	if a.chatGPTAccountID != "" {
		req.Header.Set("ChatGPT-Account-Id", a.chatGPTAccountID)
	}
	if err := a.auth.Apply(ctx, req); err != nil {
		return nil, fmt.Errorf("credentials: %w", err)
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("status %d", resp.StatusCode)
	}
	var usage codexUsage
	if err := json.NewDecoder(io.LimitReader(resp.Body, managementMaxBody)).Decode(&usage); err != nil {
		return nil, err
	}
	return &usage, nil
}

// appendCodexWindow names a window by its length: 5 h is the session, a
// week the weekly limit, anything else "other".
func appendCodexWindow(ws []quotaWindow, cw *codexUsageWindow) []quotaWindow {
	if cw == nil {
		return ws
	}
	w := quotaWindow{ID: "other", Kind: "other", Label: "Limit", UsedPercent: clampPercent(cw.UsedPercent)}
	if cw.LimitWindowSeconds != nil {
		switch mins := *cw.LimitWindowSeconds / 60; {
		case mins <= 6*60:
			w.ID, w.Kind, w.Label = "five_hour", "session", "Session"
		case mins >= 6*24*60 && mins <= 8*24*60:
			w.ID, w.Kind, w.Label = "seven_day", "weekly", "Weekly"
		default:
			w.ID = fmt.Sprintf("window_%dm", mins)
		}
	}
	if cw.ResetAt != nil && *cw.ResetAt > 0 {
		w.ResetsAt = time.Unix(*cw.ResetAt, 0).UTC().Format(time.RFC3339)
	}
	return append(ws, w)
}

func clampPercent(p float64) float64 {
	switch {
	case p < 0:
		return 0
	case p > 100:
		return 100
	}
	return p
}
