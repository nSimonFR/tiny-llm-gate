// Package server wires HTTP handlers to the resolver and manages the upstream
// HTTP client. All request/response plumbing lives here.
package server

import (
	"context"
	"crypto/sha256"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"github.com/nSimonFR/tiny-llm-gate/internal/auth"
	"github.com/nSimonFR/tiny-llm-gate/internal/config"
	"github.com/nSimonFR/tiny-llm-gate/internal/mcp"
	"github.com/nSimonFR/tiny-llm-gate/internal/resolve"
	"github.com/nSimonFR/tiny-llm-gate/internal/router"
)

// Server is the public type exposed to main.
type anthropicRoute struct {
	upstream string
	model    string
	auth     auth.Authenticator
}

type Server struct {
	// quota caches the last /v0/quota answer (quota.go).
	quota quotaCache

	cfg      *config.Config
	resolver *resolve.Resolver
	client   *http.Client
	logger   *slog.Logger
	// auths is a per-provider Authenticator, built once at startup.
	auths map[string]auth.Authenticator
	// disabled maps a provider name to the reason its authenticator failed to
	// build at startup (e.g. a missing/unreadable oauth_chatgpt credentials
	// file). Such a provider is NOT fatal to the gate: its hops fail with this
	// reason (and fall back), while every other provider + the Anthropic
	// passthrough keep serving.
	disabled map[string]string
	bridges  []*mcp.Bridge
	// anthropicAccounts is the pool of accounts applied to /v1/messages
	// requests forwarded to the Anthropic API, in priority order. Empty when
	// no auth is configured (unauthenticated passthrough).
	anthropicAccounts  []*anthropicAccount
	anthropicRoutes    map[string]anthropicRoute
	anthropicRouteKeys []string
	// currentAnthropic is the index of the sticky "current" account. The gate
	// stays on one account until it 429s, then advances this and stays on
	// the new one — see pickAnthropicAccount / nextAnthropicAccount.
	currentAnthropic atomic.Int32
	// clientKeys indexes inbound keys by SHA-256; empty = open gate.
	clientKeys map[[32]byte]*clientKey
	// managementKey is the SHA-256 of the /v0/management secret; nil when
	// management is not configured.
	managementKey *[32]byte
	codexCatalog  codexCatalogCache
	routers       map[string]*router.Router
}

// New builds a Server. The *http.Client has generous timeouts for streaming
// LLM responses but tight idle-connection limits to keep memory bounded.
func New(cfg *config.Config, logger *slog.Logger) (*Server, error) {
	transport := &http.Transport{
		// Bounded pool keeps FD + memory tight.
		MaxIdleConns:          16,
		MaxIdleConnsPerHost:   4,
		IdleConnTimeout:       60 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		// Non-streaming completions (stream:false) send NO response headers
		// until the upstream finishes generating. A document/vision request
		// with a large max_tokens (e.g. Reactive Resume's PDF resume parse,
		// max_tokens 64000 to Anthropic) can legitimately take many minutes,
		// especially under shared-OAuth rate pressure, so a tight header
		// timeout aborts valid work. 600s gives generous headroom; DialContext
		// still fails dead connections in 10s, so this only extends the
		// header-wait phase (streaming requests get headers immediately).
		ResponseHeaderTimeout: 600 * time.Second,
		// Force HTTP/1.1 for predictable streaming and lower memory
		// overhead than HTTP/2's frame buffering.
		ForceAttemptHTTP2: false,
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
	}
	auths, disabled, err := buildAuthenticators(cfg, logger)
	if err != nil {
		return nil, err
	}

	// Build MCP bridges. They share a separate HTTP client with longer
	// timeouts suited to MCP streaming responses.
	var bridges []*mcp.Bridge
	if len(cfg.MCPBridges) > 0 {
		mcpTransport := &http.Transport{
			MaxIdleConns:          8,
			MaxIdleConnsPerHost:   2,
			IdleConnTimeout:       90 * time.Second,
			TLSHandshakeTimeout:   10 * time.Second,
			ResponseHeaderTimeout: 120 * time.Second,
			ForceAttemptHTTP2:     false,
			DialContext: (&net.Dialer{
				Timeout:   10 * time.Second,
				KeepAlive: 30 * time.Second,
			}).DialContext,
		}
		mcpClient := &http.Client{Transport: mcpTransport}
		for name, bcfg := range cfg.MCPBridges {
			br, err := mcp.NewBridge(name, bcfg, mcpClient, logger)
			if err != nil {
				return nil, fmt.Errorf("mcp_bridge %q: %w", name, err)
			}
			bridges = append(bridges, br)
		}
	}

	// Build the Anthropic frontend account pool (applied to /v1/messages
	// requests forwarded upstream). EffectiveAccounts folds a legacy single
	// Auth field into a one-element slice, so this handles both shapes.
	var anthropicAccounts []*anthropicAccount
	anthropicRoutes := map[string]anthropicRoute{}
	if cfg.Anthropic != nil {
		for _, ac := range cfg.Anthropic.EffectiveAccounts() {
			authn, err := auth.Build(authConfigFromConfig(ac.Auth, logger))
			if err != nil {
				return nil, fmt.Errorf("anthropic account %q: auth: %w", ac.Name, err)
			}
			anthropicAccounts = append(anthropicAccounts, &anthropicAccount{name: ac.Name, email: ac.Email, auth: authn})
		}
		for model, route := range cfg.Anthropic.Routes {
			authn, err := auth.Build(authConfigFromConfig(route.Auth, logger))
			if err != nil {
				return nil, fmt.Errorf("anthropic route %q: auth: %w", model, err)
			}
			upstream := route.Upstream
			if upstream == "" {
				upstream = cfg.Anthropic.Upstream
			}
			anthropicRoutes[model] = anthropicRoute{upstream: upstream, model: route.Model, auth: authn}
		}
	}
	anthropicRouteKeys := make([]string, 0, len(anthropicRoutes))
	for model := range anthropicRoutes {
		anthropicRouteKeys = append(anthropicRouteKeys, model)
	}
	sort.Slice(anthropicRouteKeys, func(i, j int) bool { return len(anthropicRouteKeys[i]) > len(anthropicRouteKeys[j]) })

	resolver := resolve.New(cfg)
	clientKeys, err := buildClientKeys(cfg, resolver)
	if err != nil {
		return nil, err
	}

	var managementKey *[32]byte
	if cfg.Management != nil {
		secret, err := cfg.Management.LoadKey()
		if err != nil {
			return nil, err
		}
		h := sha256.Sum256([]byte(secret))
		managementKey = &h
	}

	// No overall Timeout — streaming responses can legitimately run for
	// minutes. Per-phase timeouts live on the Transport.
	client := &http.Client{Transport: transport}
	return &Server{
		cfg:                cfg,
		resolver:           resolver,
		clientKeys:         clientKeys,
		client:             client,
		routers:            buildRouters(cfg, client, logger),
		logger:             logger,
		auths:              auths,
		disabled:           disabled,
		bridges:            bridges,
		anthropicAccounts:  anthropicAccounts,
		anthropicRoutes:    anthropicRoutes,
		anthropicRouteKeys: anthropicRouteKeys,
		managementKey:      managementKey,
	}, nil
}

func (s *Server) matchAnthropicRoute(model string) (string, anthropicRoute, bool) {
	if route, ok := s.anthropicRoutes[model]; ok {
		return model, route, true
	}
	for _, prefix := range s.anthropicRouteKeys {
		if strings.HasPrefix(model, prefix+"-") {
			return prefix, s.anthropicRoutes[prefix], true
		}
	}
	return "", anthropicRoute{}, false
}

// buildAuthenticators constructs one auth.Authenticator per provider based on
// config. Providers without authentication get no entry — sendUpstream treats
// missing as "send without auth header".
func buildAuthenticators(cfg *config.Config, logger *slog.Logger) (map[string]auth.Authenticator, map[string]string, error) {
	out := make(map[string]auth.Authenticator, len(cfg.Providers))
	disabled := make(map[string]string)
	for name, p := range cfg.Providers {
		a := p.EffectiveAuth()
		if a == nil {
			continue
		}
		authn, err := auth.Build(authConfigFromConfig(a, logger))
		if err != nil {
			// Non-fatal: one provider's auth failing (e.g. a missing or
			// unreadable oauth_chatgpt credentials file) must NOT take down the
			// whole gate — and with it every other provider plus the Anthropic
			// passthrough. Log loudly and disable just this provider; hops
			// routed to it fail with this reason (and fall back), while the
			// rest of the gate keeps serving.
			logger.Error("provider auth init failed; provider disabled",
				"provider", name, "err", err)
			disabled[name] = err.Error()
			continue
		}
		if authn != nil {
			out[name] = authn
		}
	}
	return out, disabled, nil
}

// authConfigFromConfig converts a config.Auth to an auth.AuthConfig. The
// logger is used by the oauth_chatgpt strategy to log refresh events.
func authConfigFromConfig(a *config.Auth, logger *slog.Logger) *auth.AuthConfig {
	if a == nil {
		return nil
	}
	return &auth.AuthConfig{
		Type:      a.Type,
		Token:     a.Token,
		TokenFile: a.TokenFile,
		File:      a.File,
		Issuer:    a.Issuer,
		ClientID:  a.ClientID,
		Logger:    logger,
	}
}

// Handler returns the HTTP handler for this server.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()

	// OpenAI / OpenRouter frontends. /api/v1 is OpenRouter's base path, so an
	// OpenRouter app works by swapping only its host.
	for _, p := range []string{"/v1", "/api/v1"} {
		mux.HandleFunc("POST "+p+"/chat/completions", s.guard(s.handleChatCompletions))
		mux.HandleFunc("POST "+p+"/embeddings", s.guard(s.handleEmbeddings))
		mux.HandleFunc("POST "+p+"/responses", s.guard(s.handleResponses))
		mux.HandleFunc("POST "+p+"/messages", s.guard(s.handleAnthropicMessages))
		mux.HandleFunc("GET "+p+"/models", s.guard(s.handleModels))
		mux.HandleFunc("GET "+p+"/models/user", s.guard(s.handleModels))
		mux.HandleFunc("GET "+p+"/models/{id...}", s.guard(s.handleModel))
		mux.HandleFunc("GET "+p+"/key", s.guard(s.handleKey))
		mux.HandleFunc("GET "+p+"/auth/key", s.guard(s.handleKey))
		mux.HandleFunc("GET "+p+"/credits", s.guard(s.handleCredits))
	}

	// Gemini frontend. The Gemini URL form is /v1beta/models/{model}:action
	// where `:action` is a suffix on the final path segment, not a separator
	// Go's ServeMux handles natively. We route by prefix and dispatch on the
	// action in a single handler.
	mux.HandleFunc("GET /v1beta/models", s.guard(s.handleGeminiModels))
	mux.HandleFunc("POST /v1beta/models/", s.guard(s.routeGemini))

	if s.managementKey != nil {
		mux.HandleFunc("GET /v0/management/auth-files", s.management(s.handleAuthFiles))
		mux.HandleFunc("POST /v0/management/api-call", s.management(s.handleAPICall))
		mux.HandleFunc("POST /v0/management/reset-quota", s.management(s.handleResetQuota))
	}

	if s.cfg.Quota != nil {
		// No guard: it serves usage percentages only, never a token.
		mux.HandleFunc("GET /v0/quota", s.handleQuota)
	}

	if s.cfg.CodexCatalog != nil {
		mux.HandleFunc("GET /codex/models", s.guard(s.handleCodexCatalog))
	}

	// Health and readiness
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /ready", s.handleReady)

	// MCP bridges
	for _, br := range s.bridges {
		br.RegisterRoutes(mux)
	}

	return withRequestID(mux)
}

// routeGemini dispatches /v1beta/models/{model}:action to the right handler.
// Splitting on the last colon gives us the action suffix.
func (s *Server) routeGemini(w http.ResponseWriter, r *http.Request) {
	// Find last ':' in the path — the action separator Gemini uses.
	path := r.URL.Path
	colon := -1
	for i := len(path) - 1; i >= 0; i-- {
		if path[i] == ':' {
			colon = i
			break
		}
		if path[i] == '/' {
			break
		}
	}
	if colon < 0 {
		writeJSONError(w, http.StatusNotFound, "expected /v1beta/models/{model}:action")
		return
	}
	action := path[colon+1:]
	switch action {
	case "generateContent":
		s.handleGenerateContent(w, r)
	case "streamGenerateContent":
		s.handleStreamGenerateContent(w, r)
	case "embedContent":
		s.handleEmbedContent(w, r)
	case "batchEmbedContents":
		s.handleBatchEmbedContents(w, r)
	default:
		writeJSONError(w, http.StatusNotFound, "unknown Gemini action: "+action)
	}
}

// Shutdown gracefully closes idle upstream connections and MCP bridges.
func (s *Server) Shutdown(ctx context.Context) error {
	for _, br := range s.bridges {
		_ = br.Shutdown(ctx)
	}
	s.client.CloseIdleConnections()
	return nil
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ok"}` + "\n"))
}

func (s *Server) handleReady(w http.ResponseWriter, _ *http.Request) {
	// Phase 1: readiness == config loaded. Upstream probes come later.
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ready"}` + "\n"))
}
