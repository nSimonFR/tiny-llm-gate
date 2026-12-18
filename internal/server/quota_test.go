package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/nSimonFR/tiny-llm-gate/internal/config"
)

func TestQuotaServesCodexWindowsWithoutAKey(t *testing.T) {
	calls := 0
	var gotPath, gotAccount, gotAuth string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		gotPath, gotAccount, gotAuth = r.URL.Path, r.Header.Get("ChatGPT-Account-Id"), r.Header.Get("Authorization")
		_, _ = w.Write([]byte(`{"plan_type":"plus","rate_limit":{
			"primary_window":{"used_percent":19,"limit_window_seconds":18000,"reset_at":1797600552},
			"secondary_window":{"used_percent":131,"limit_window_seconds":604800,"reset_at":1798056802}}}`))
	}))
	defer upstream.Close()
	s := buildManagementServer(t, upstream)
	s.cfg.Quota = &config.Quota{ProviderInstanceID: "codex"}
	h := s.Handler()

	rec := managementRequest(t, h, http.MethodGet, "/v0/quota", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	if strings.Contains(rec.Body.String(), "codex@example.com") {
		t.Errorf("quota leaks the account email: %s", rec.Body)
	}
	var got quotaResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Version != 1 || len(got.Accounts) != 1 {
		t.Fatalf("got %+v", got)
	}
	a := got.Accounts[0]
	if a.ID != "codex:chatgpt" || a.Label != "ChatGPT plus" || a.ProviderInstanceID != "codex" {
		t.Errorf("account %+v", a)
	}
	want := []quotaWindow{
		{ID: "five_hour", Kind: "session", Label: "Session", UsedPercent: 19, ResetsAt: "2026-12-18T13:29:12Z"},
		{ID: "seven_day", Kind: "weekly", Label: "Weekly", UsedPercent: 100, ResetsAt: "2026-12-23T20:13:22Z"},
	}
	if len(a.Windows) != 2 || a.Windows[0] != want[0] || a.Windows[1] != want[1] {
		t.Errorf("windows %+v, want %+v", a.Windows, want)
	}
	if gotPath != "/backend-api/wham/usage" || gotAccount != "acct-123" || !strings.HasPrefix(gotAuth, "Bearer ") {
		t.Errorf("upstream got path=%q account=%q auth=%q", gotPath, gotAccount, gotAuth)
	}

	// A second read within the TTL is served from the cache.
	managementRequest(t, h, http.MethodGet, "/v0/quota", "", nil)
	if calls != 1 {
		t.Errorf("upstream called %d times, want 1", calls)
	}
}

func TestQuotaDropsAnAccountWhoseReadFails(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer upstream.Close()
	s := buildManagementServer(t, upstream)
	s.cfg.Quota = &config.Quota{}
	rec := managementRequest(t, s.Handler(), http.MethodGet, "/v0/quota", "", nil)
	if rec.Code != http.StatusOK || strings.TrimSpace(rec.Body.String()) != `{"version":1,"accounts":[]}` {
		t.Errorf("status %d body %s", rec.Code, rec.Body)
	}
}

func TestQuotaIsNotServedUnlessConfigured(t *testing.T) {
	rec := managementRequest(t, buildManagementServer(t, nil).Handler(), http.MethodGet, "/v0/quota", "", nil)
	if rec.Code != http.StatusNotFound {
		t.Errorf("status %d, want 404", rec.Code)
	}
}
