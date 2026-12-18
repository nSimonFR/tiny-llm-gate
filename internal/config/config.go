// Package config loads and validates tiny-llm-gate YAML configuration.
package config

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// Config is the root configuration.
type Config struct {
	Listen     string               `yaml:"listen"`
	Providers  map[string]Provider  `yaml:"providers"`
	Models     map[string]Model     `yaml:"models"`
	Aliases    map[string]string    `yaml:"aliases"`
	MCPBridges map[string]MCPBridge `yaml:"mcp_bridges,omitempty"`
	Anthropic  *Anthropic           `yaml:"anthropic,omitempty"`
	// ClientKeys gates the LLM routes behind inbound API keys. Empty keeps
	// the gate open (any caller, any model).
	ClientKeys []ClientKey `yaml:"client_keys,omitempty"`
	// Management exposes the subscription accounts (anthropic.accounts and
	// oauth_chatgpt providers) through a CLIProxyAPI-compatible
	// /v0/management API, so T3 Code can add the gate as a usage hub. Unset
	// keeps the routes unregistered.
	Management *Management `yaml:"management,omitempty"`
	// Quota serves GET /v0/quota: the oauth_chatgpt providers' usage windows
	// in T3 Code's HTTP quota format, read-only and without a key, so a T3
	// policy can name the gate as a usage source without holding a
	// credential. Unset keeps the route unregistered.
	Quota *Quota `yaml:"quota,omitempty"`
	// CodexCatalog serves GET /codex/models in Codex CLI's own catalog format,
	// so a Codex model provider can point model_catalog_url at the gate and
	// list exactly these models. Unset keeps the route unregistered.
	CodexCatalog *CodexCatalog `yaml:"codex_catalog,omitempty"`
	// DiscoverInterval is how often discovering providers are re-polled
	// (Go duration). Default 10m.
	DiscoverInterval string `yaml:"discover_interval,omitempty"`
	// Routers are virtual models: each user turn, a classifier picks which of
	// the router's tiers serves the request.
	Routers map[string]Router `yaml:"routers,omitempty"`
}

// Router is a virtual model that asks a decision model (TypeSafe Jev) a few
// yes/no questions once per user turn, then serves the turn on the cheapest
// tier no fired question escalates past.
type Router struct {
	Classifier RouterClassifier `yaml:"classifier"`
	// Tiers are model, alias or anthropic route names, cheapest first.
	// tiers[0] serves a turn where no question fires.
	Tiers []string `yaml:"tiers"`
	// OnError serves the turn when the classifier fails. Default: last tier.
	OnError   string                    `yaml:"on_error,omitempty"`
	Questions map[string]RouterQuestion `yaml:"questions"`
	// MaxStateChars caps the text sent to the classifier. Default 4000.
	MaxStateChars int `yaml:"max_state_chars,omitempty"`
	// CacheTTL (Go duration, default 6h) and CacheEntries (default 1024)
	// bound the per-turn decision cache.
	CacheTTL     string `yaml:"cache_ttl,omitempty"`
	CacheEntries int    `yaml:"cache_entries,omitempty"`
}

// RouterClassifier is the decision-model endpoint.
type RouterClassifier struct {
	// Endpoint defaults to TypeSafe's https://api.typesafe.ai/v1/systemone.
	Endpoint string `yaml:"endpoint,omitempty"`
	// Model pins a snapshot (e.g. jev-1.13.0): calibration drifts across versions.
	Model     string `yaml:"model"`
	Auth      *Auth  `yaml:"auth,omitempty"`
	TimeoutMS int    `yaml:"timeout_ms,omitempty"`
}

// RouterQuestion is one yes/no question. When the classifier's probability of
// "yes" reaches Threshold, the turn is served on at least EscalateTo.
type RouterQuestion struct {
	Instructions string  `yaml:"instructions"`
	EscalateTo   string  `yaml:"escalate_to"`
	Threshold    float64 `yaml:"threshold"`
}

// Router defaults.
const (
	DefaultRouterEndpoint      = "https://api.typesafe.ai/v1/systemone"
	DefaultRouterTimeout       = 1500 * time.Millisecond
	DefaultRouterMaxStateChars = 4000
	DefaultRouterCacheTTL      = 6 * time.Hour
	DefaultRouterCacheEntries  = 1024
	// MaxRouterQuestions is Jev's per-request question ceiling.
	MaxRouterQuestions = 8
)

// Timeout returns TimeoutMS as a duration, defaulting to 1.5s.
func (c RouterClassifier) Timeout() time.Duration {
	if c.TimeoutMS > 0 {
		return time.Duration(c.TimeoutMS) * time.Millisecond
	}
	return DefaultRouterTimeout
}

// TTL returns CacheTTL, defaulting to 6h.
func (r Router) TTL() time.Duration {
	if d, err := time.ParseDuration(r.CacheTTL); err == nil && d > 0 {
		return d
	}
	return DefaultRouterCacheTTL
}

// ErrorTier returns OnError, defaulting to the last tier.
func (r Router) ErrorTier() string {
	if r.OnError != "" {
		return r.OnError
	}
	return r.Tiers[len(r.Tiers)-1]
}

// DiscoverEvery returns DiscoverInterval, defaulting to 10 minutes.
func (c *Config) DiscoverEvery() time.Duration {
	if d, err := time.ParseDuration(c.DiscoverInterval); err == nil && d > 0 {
		return d
	}
	return 10 * time.Minute
}

// CodexCatalog picks the models Codex CLI may list. Entries are cloned from
// the upstream ChatGPT catalog fetched through Provider (a codex provider), so
// each keeps its instructions and tool settings, then renamed to the gate id.
type CodexCatalog struct {
	Provider string `yaml:"provider"`
	// Models are picker entries, in order: a model or alias name, a glob with
	// `*` (`gpt-6*`), `@provider` for all of its models, or `!glob` to drop
	// earlier matches. Globs cover declared and discovered models.
	Models []string `yaml:"models"`
	// Template is the upstream slug cloned for a model the upstream catalog
	// does not list (non-codex providers). Empty = the first upstream entry.
	Template string `yaml:"template,omitempty"`
	// ClientVersion is sent upstream when the caller sends none.
	ClientVersion string `yaml:"client_version,omitempty"`
}

// Quota configures GET /v0/quota.
type Quota struct {
	// ProviderInstanceID ties the accounts to a T3 provider instance
	// (e.g. "codex"), so T3 shows them beside that provider's threads.
	ProviderInstanceID string `yaml:"provider_instance_id,omitempty"`
}

// Management is the credential for the /v0/management routes. Exactly one of
// Key/KeyFile is set; KeyFile is read once at startup. It is separate from
// client_keys because it can read every account's quota.
type Management struct {
	Key     string `yaml:"key,omitempty"`
	KeyFile string `yaml:"key_file,omitempty"`
}

// LoadKey returns the management secret, reading KeyFile (trimmed) when set.
func (m Management) LoadKey() (string, error) {
	return ClientKey{Name: "management", Key: m.Key, KeyFile: m.KeyFile}.LoadKey()
}

// ClientKey is one inbound credential. Exactly one of Key/KeyFile is set;
// KeyFile is read once at startup.
type ClientKey struct {
	Name    string `yaml:"name"`
	Key     string `yaml:"key,omitempty"`
	KeyFile string `yaml:"key_file,omitempty"`
	// Models is an allowlist: model/alias names, `vendor/model` ids, or
	// prefix globs ending in `*` (`*` alone = everything). Empty = all.
	Models []string `yaml:"models,omitempty"`
	// RPM caps requests per minute (fixed window). 0 = unlimited.
	RPM int `yaml:"rpm,omitempty"`
}

// ModelInfo is optional catalog metadata served by GET /v1/models in the
// OpenRouter shape. Pricing values are USD per token, as strings.
type ModelInfo struct {
	Name                string   `yaml:"name,omitempty"`
	Vendor              string   `yaml:"vendor,omitempty"`
	Description         string   `yaml:"description,omitempty"`
	Created             int64    `yaml:"created,omitempty"`
	ContextLength       int      `yaml:"context_length,omitempty"`
	MaxOutputTokens     int      `yaml:"max_output_tokens,omitempty"`
	InputModalities     []string `yaml:"input_modalities,omitempty"`
	OutputModalities    []string `yaml:"output_modalities,omitempty"`
	Tokenizer           string   `yaml:"tokenizer,omitempty"`
	SupportedParameters []string `yaml:"supported_parameters,omitempty"`
	Pricing             *Pricing `yaml:"pricing,omitempty"`
}

type Pricing struct {
	Prompt     string `yaml:"prompt,omitempty" json:"prompt"`
	Completion string `yaml:"completion,omitempty" json:"completion"`
	Request    string `yaml:"request,omitempty" json:"request,omitempty"`
	Image      string `yaml:"image,omitempty" json:"image,omitempty"`
}

// Anthropic configures the pass-through proxy for Anthropic's /v1/messages
// API. When set, tiny-llm-gate exposes POST /v1/messages and forwards each
// request to Upstream with the configured credentials applied. Intended to
// sit behind an observability layer (e.g. Tailscale Aperture) so the full
// request and response are logged there.
type Anthropic struct {
	// Upstream is the Anthropic API root (e.g. "https://api.anthropic.com").
	Upstream string `yaml:"upstream"`
	// Auth configures the upstream credentials for a single account.
	// Typically a bearer token acquired via `claude setup-token` and stored
	// in a file managed by a secret-management system (e.g. agenix).
	// Mutually exclusive with Accounts.
	Auth *Auth `yaml:"auth,omitempty"`
	// Accounts configures two or more upstream accounts. The gate stays on
	// one account (sticky) until it receives a 429, then fails over to the
	// next account and stays there — see EffectiveAccounts and the server's
	// account-selection logic. Mutually exclusive with Auth.
	Accounts []AnthropicAccount `yaml:"accounts,omitempty"`
	// Routes override the passthrough for client model ids. A key matches both
	// itself and versioned variants beginning with key + "-".
	Routes map[string]AnthropicRoute `yaml:"routes,omitempty"`
}

// AnthropicRoute forwards one Anthropic model id to another Messages-compatible
// upstream, optionally rewriting the model field and applying separate auth.
type AnthropicRoute struct {
	// Upstream is the API root (e.g. "https://gw.asale.ai"). When empty, the
	// top-level Anthropic upstream is used.
	Upstream string `yaml:"upstream,omitempty"`
	// Model is the upstream model id to place in the request body. When empty,
	// the client-supplied model id is forwarded unchanged.
	Model string `yaml:"model,omitempty"`
	// Auth configures route-specific upstream credentials. Optional.
	Auth *Auth `yaml:"auth,omitempty"`
}

// AnthropicAccount is one credential in a multi-account Anthropic pool.
type AnthropicAccount struct {
	// Name identifies the account in logs (e.g. "acct1"). Must be unique
	// within Accounts.
	Name string `yaml:"name"`
	Auth *Auth  `yaml:"auth"`
	// Email labels the account on the management API so usage hubs can
	// match it with the same account signed in elsewhere. Optional.
	Email string `yaml:"email,omitempty"`
}

// EffectiveAccounts normalizes the Anthropic config into an ordered account
// list, folding the legacy single Auth field into a one-element slice so
// callers only need to handle one shape. Returns nil when unauthenticated
// (no Auth, no Accounts) — requests are then sent without credentials.
func (a *Anthropic) EffectiveAccounts() []AnthropicAccount {
	if a == nil {
		return nil
	}
	if len(a.Accounts) > 0 {
		return a.Accounts
	}
	if a.Auth != nil {
		return []AnthropicAccount{{Name: "default", Auth: a.Auth}}
	}
	return nil
}

// MCPBridge configures an MCP protocol transport bridge. It accepts
// connections using one MCP transport (frontend) and forwards JSON-RPC
// messages to an upstream MCP server using another transport (backend).
type MCPBridge struct {
	// Frontend is the transport exposed to clients. Supported: "sse".
	Frontend string `yaml:"frontend"`
	// Backend is the transport used to reach the upstream. Supported: "streamable_http".
	Backend string `yaml:"backend"`
	// UpstreamURL is the upstream MCP endpoint.
	UpstreamURL string `yaml:"upstream_url"`
	// PathPrefix is the URL prefix for this bridge's routes (e.g. "/mcp/affine").
	PathPrefix string `yaml:"path_prefix"`
	// Auth configures authentication for the upstream connection. Optional.
	Auth *Auth `yaml:"auth,omitempty"`
}

// Provider describes one upstream LLM endpoint.
type Provider struct {
	// Type selects the backend implementation. Supported: "openai" (plain
	// OpenAI-compatible), "codex" (ChatGPT/Codex Responses API — the request
	// and response are translated to/from OpenAI shape in-process).
	Type string `yaml:"type"`
	// BaseURL is the upstream root. For "openai" this is the /v1 root
	// (e.g. "http://host:port/v1"); for "codex" it is the Codex backend root
	// (e.g. "https://chatgpt.com/backend-api/codex"), to which "/responses"
	// is appended.
	BaseURL string `yaml:"base_url"`
	// APIKey is a shorthand for `auth: { type: bearer, token: <value> }`.
	// Kept for backwards compatibility with simple configs. Do not set when
	// `auth` is present — validation rejects the combination.
	APIKey string `yaml:"api_key"`
	// Auth describes how to authenticate upstream requests. Optional: when
	// absent and APIKey is empty, requests are sent unauthenticated.
	Auth *Auth `yaml:"auth,omitempty"`
	// Discover polls the upstream's model list and routes every id it finds,
	// named DiscoverPrefix + id. Declared models and aliases win on a clash.
	Discover       bool   `yaml:"discover,omitempty"`
	DiscoverPrefix string `yaml:"discover_prefix,omitempty"`
	// DiscoverOnly keeps upstream ids matching one of these `*` globs. Empty
	// keeps all. Matters for a paid market listing hundreds of models.
	DiscoverOnly []string `yaml:"discover_only,omitempty"`
}

// Auth is the upstream authentication strategy.
type Auth struct {
	// Type is the auth strategy. Supported: "bearer" and "oauth_chatgpt".
	Type string `yaml:"type"`

	// Token is the bearer token value. Mutually exclusive with TokenFile.
	// (bearer only)
	Token string `yaml:"token,omitempty"`
	// TokenFile is a path to a file containing the bearer token. The file
	// is re-read on every request so an external process can rotate it.
	// Alternative to Token for secret-management systems (e.g. agenix).
	// (bearer only)
	TokenFile string `yaml:"token_file,omitempty"`

	// File is the credentials file for "oauth_chatgpt" — a JSON document
	// holding at least a refresh_token (flat, or nested under "tokens"). The
	// gate refreshes the access token on demand against Issuer and owns the
	// refresh lineage.
	File string `yaml:"file,omitempty"`
	// Issuer and ClientID override the "oauth_chatgpt" OAuth defaults. Empty
	// uses the built-in Codex desktop values.
	Issuer   string `yaml:"issuer,omitempty"`
	ClientID string `yaml:"client_id,omitempty"`
}

// Model binds a canonical model name to a provider and an upstream model id.
type Model struct {
	Provider      string   `yaml:"provider"`
	UpstreamModel string   `yaml:"upstream_model"`
	Fallback      []string `yaml:"fallback,omitempty"`
	// FallbackOnStatus replaces the default retry policy when non-empty.
	// By default only 5xx can fall through; use [429] for quota-only overflow.
	FallbackOnStatus []int `yaml:"fallback_on_status,omitempty"`
	// DefaultEmbedDimensions, when set, is injected into embedding requests
	// that arrive without an explicit dimension parameter (Gemini
	// outputDimensionality / OpenAI dimensions). Prevents Matryoshka-capable
	// models from returning their full native dimension when the client
	// SDK omits the field.
	DefaultEmbedDimensions *int `yaml:"default_embed_dimensions,omitempty"`
	// ReasoningEffort, when set, is injected into chat/completions requests
	// that arrive without an explicit "reasoning_effort" field. Used to force
	// a fixed effort level on hybrid-reasoning upstreams (e.g. Ollama honors
	// "none" to disable a Qwen model's thinking, which the /v1 endpoint
	// otherwise ignores for the `think` field). Valid values are upstream
	// defined (Ollama: high|medium|low|max|none).
	ReasoningEffort *string `yaml:"reasoning_effort,omitempty"`
	// Info is optional catalog metadata; Info.Vendor also names the model's
	// `vendor/name` id (default: the provider name).
	Info *ModelInfo `yaml:"info,omitempty"`
}

// Vendor is the namespace of the model's `vendor/name` id.
func (m Model) Vendor() string {
	if m.Info != nil && m.Info.Vendor != "" {
		return m.Info.Vendor
	}
	return m.Provider
}

// Load reads and validates a YAML config file.
func Load(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config: %w", err)
	}
	return Parse(data)
}

// Parse validates a YAML config from bytes.
func Parse(data []byte) (*Config, error) {
	var c Config
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("parse yaml: %w", err)
	}
	if err := c.validate(); err != nil {
		return nil, fmt.Errorf("invalid config: %w", err)
	}
	return &c, nil
}

func (c *Config) validate() error {
	if c.Listen == "" {
		c.Listen = "127.0.0.1:4001"
	}
	if len(c.Providers) == 0 {
		return errors.New("no providers defined")
	}
	for name, p := range c.Providers {
		if p.Type == "" {
			return fmt.Errorf("provider %q: type is required", name)
		}
		if p.Type != "openai" && p.Type != "codex" && p.Type != "anthropic" {
			return fmt.Errorf("provider %q: unknown type %q (supported: openai, codex, anthropic)", name, p.Type)
		}
		if p.BaseURL == "" {
			return fmt.Errorf("provider %q: base_url is required", name)
		}
		// A routable "anthropic" provider authenticates via the top-level
		// anthropic account pool, not its own auth — require the pool and
		// reject per-provider auth to keep the contract unambiguous.
		if p.Type == "anthropic" {
			if c.Anthropic == nil || (len(c.Anthropic.Accounts) == 0 && c.Anthropic.Auth == nil) {
				return fmt.Errorf("provider %q: type anthropic requires a top-level anthropic pool (accounts/auth)", name)
			}
			if p.Auth != nil || p.APIKey != "" {
				return fmt.Errorf("provider %q: type anthropic uses the shared anthropic pool; do not set auth/api_key", name)
			}
		}
		if p.Discover && p.Type == "anthropic" {
			return fmt.Errorf("provider %q: discover is not supported for type anthropic", name)
		}
		if p.APIKey != "" && p.Auth != nil {
			return fmt.Errorf("provider %q: use either api_key or auth, not both", name)
		}
		if p.Auth != nil {
			if err := validateAuth(name, p.Auth); err != nil {
				return err
			}
		}
	}
	if len(c.Models) == 0 && !c.anyDiscover() {
		return errors.New("no models defined")
	}
	for name, m := range c.Models {
		if m.Provider == "" {
			return fmt.Errorf("model %q: provider is required", name)
		}
		if _, ok := c.Providers[m.Provider]; !ok {
			return fmt.Errorf("model %q: unknown provider %q", name, m.Provider)
		}
		if m.UpstreamModel == "" {
			return fmt.Errorf("model %q: upstream_model is required", name)
		}
		for _, f := range m.Fallback {
			if _, ok := c.Models[f]; !ok {
				return fmt.Errorf("model %q: unknown fallback %q", name, f)
			}
			if f == name {
				return fmt.Errorf("model %q: cannot fallback to itself", name)
			}
		}
	}
	for alias, target := range c.Aliases {
		if _, ok := c.Aliases[target]; ok {
			// chained alias — resolver handles cycle detection at runtime.
			continue
		}
		_, isModel := c.Models[target]
		_, isRouter := c.Routers[target]
		if !isModel && !isRouter {
			return fmt.Errorf("alias %q: target %q is not a model, alias or router", alias, target)
		}
	}
	if err := c.validateMCPBridges(); err != nil {
		return err
	}
	if c.Anthropic != nil {
		if err := c.validateAnthropic(); err != nil {
			return err
		}
	}
	if c.DiscoverInterval != "" {
		if _, err := time.ParseDuration(c.DiscoverInterval); err != nil {
			return fmt.Errorf("discover_interval: %w", err)
		}
	}
	if m := c.Management; m != nil && (m.Key == "") == (m.KeyFile == "") {
		return errors.New("management: set exactly one of key or key_file")
	}
	if err := c.validateRouters(); err != nil {
		return err
	}
	if err := c.validateCodexCatalog(); err != nil {
		return err
	}
	return c.validateClientKeys()
}

func (c *Config) validateClientKeys() error {
	names := make(map[string]bool, len(c.ClientKeys))
	for i, k := range c.ClientKeys {
		if k.Name == "" {
			return fmt.Errorf("client_keys[%d]: name is required", i)
		}
		if names[k.Name] {
			return fmt.Errorf("client_keys: duplicate name %q", k.Name)
		}
		names[k.Name] = true
		if (k.Key == "") == (k.KeyFile == "") {
			return fmt.Errorf("client key %q: set exactly one of key or key_file", k.Name)
		}
		if k.RPM < 0 {
			return fmt.Errorf("client key %q: rpm must be >= 0", k.Name)
		}
	}
	return nil
}

// LoadKey returns the key's secret, reading KeyFile (trimmed) when set.
func (k ClientKey) LoadKey() (string, error) {
	if k.KeyFile == "" {
		return k.Key, nil
	}
	b, err := os.ReadFile(k.KeyFile)
	if err != nil {
		return "", fmt.Errorf("client key %q: %w", k.Name, err)
	}
	s := string(bytes.TrimSpace(b))
	if s == "" {
		return "", fmt.Errorf("client key %q: key_file is empty", k.Name)
	}
	return s, nil
}

func (c *Config) validateAnthropic() error {
	a := c.Anthropic
	if a.Upstream == "" {
		return errors.New("anthropic: upstream is required")
	}
	if a.Auth != nil && len(a.Accounts) > 0 {
		return errors.New("anthropic: use either auth or accounts, not both")
	}
	if a.Auth != nil {
		if err := validateAuth("anthropic", a.Auth); err != nil {
			return err
		}
	}
	for model, route := range a.Routes {
		if model == "" {
			return errors.New("anthropic: route model id is empty")
		}
		if route.Auth != nil {
			if err := validateAuth("anthropic route "+model, route.Auth); err != nil {
				return err
			}
		}
	}
	seen := make(map[string]bool, len(a.Accounts))
	for i, acct := range a.Accounts {
		if acct.Name == "" {
			return fmt.Errorf("anthropic: account %d: name is required", i)
		}
		if seen[acct.Name] {
			return fmt.Errorf("anthropic: duplicate account name %q", acct.Name)
		}
		seen[acct.Name] = true
		if acct.Auth == nil {
			return fmt.Errorf("anthropic: account %q: auth is required", acct.Name)
		}
		if err := validateAuth(fmt.Sprintf("anthropic account %q", acct.Name), acct.Auth); err != nil {
			return err
		}
	}
	return nil
}

func (c *Config) validateMCPBridges() error {
	if len(c.MCPBridges) == 0 {
		return nil
	}
	seen := make(map[string]string) // path_prefix → bridge name
	for name, b := range c.MCPBridges {
		if b.Frontend != "sse" {
			return fmt.Errorf("mcp_bridge %q: unsupported frontend %q (supported: sse)", name, b.Frontend)
		}
		if b.Backend != "streamable_http" {
			return fmt.Errorf("mcp_bridge %q: unsupported backend %q (supported: streamable_http)", name, b.Backend)
		}
		if b.UpstreamURL == "" {
			return fmt.Errorf("mcp_bridge %q: upstream_url is required", name)
		}
		if b.PathPrefix == "" || b.PathPrefix[0] != '/' {
			return fmt.Errorf("mcp_bridge %q: path_prefix must start with /", name)
		}
		if other, dup := seen[b.PathPrefix]; dup {
			return fmt.Errorf("mcp_bridge %q: path_prefix %q conflicts with bridge %q", name, b.PathPrefix, other)
		}
		seen[b.PathPrefix] = name
		if b.Auth != nil {
			if err := validateAuth("mcp_bridge "+name, b.Auth); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateAuth(providerName string, a *Auth) error {
	switch a.Type {
	case "bearer":
		if a.Token == "" && a.TokenFile == "" {
			return fmt.Errorf("provider %q: auth.type=bearer requires auth.token or auth.token_file", providerName)
		}
		if a.Token != "" && a.TokenFile != "" {
			return fmt.Errorf("provider %q: use either auth.token or auth.token_file, not both", providerName)
		}
	case "oauth_chatgpt":
		if a.File == "" {
			return fmt.Errorf("provider %q: auth.type=oauth_chatgpt requires auth.file", providerName)
		}
	default:
		return fmt.Errorf("provider %q: unknown auth.type %q (supported: bearer, oauth_chatgpt)", providerName, a.Type)
	}
	return nil
}

// EffectiveAuth returns the authentication strategy for a provider, folding
// the legacy APIKey field into a bearer Auth. Returns nil when no auth is
// configured (unauthenticated upstream).
func (p Provider) EffectiveAuth() *Auth {
	if p.Auth != nil {
		return p.Auth
	}
	if p.APIKey != "" {
		return &Auth{Type: "bearer", Token: p.APIKey}
	}
	return nil
}

func (c *Config) validateCodexCatalog() error {
	cc := c.CodexCatalog
	if cc == nil {
		return nil
	}
	if p, ok := c.Providers[cc.Provider]; !ok || p.Type != "codex" {
		return fmt.Errorf("codex_catalog: provider %q must be a codex provider", cc.Provider)
	}
	if len(cc.Models) == 0 {
		return errors.New("codex_catalog: models is empty")
	}
	seen := map[string]bool{}
	for _, m := range cc.Models {
		if strings.ContainsRune(m, '*') || strings.HasPrefix(m, "!") {
			continue
		}
		if p, ok := strings.CutPrefix(m, "@"); ok {
			if _, known := c.Providers[p]; !known {
				return fmt.Errorf("codex_catalog: unknown provider %q", m)
			}
			continue
		}
		_, isModel := c.Models[m]
		_, isAlias := c.Aliases[m]
		_, isRouter := c.Routers[m]
		if !isModel && !isAlias && !isRouter {
			return fmt.Errorf("codex_catalog: %q is not a model, alias or router", m)
		}
		if seen[m] {
			return fmt.Errorf("codex_catalog: %q listed twice", m)
		}
		seen[m] = true
	}
	return nil
}

func (c *Config) validateRouters() error {
	for name, r := range c.Routers {
		if name == "" {
			return errors.New("routers: name is empty")
		}
		if _, ok := c.Models[name]; ok {
			return fmt.Errorf("router %q: name clashes with a model", name)
		}
		if _, ok := c.Aliases[name]; ok {
			return fmt.Errorf("router %q: name clashes with an alias", name)
		}
		if c.Anthropic != nil {
			if _, ok := c.Anthropic.Routes[name]; ok {
				return fmt.Errorf("router %q: name clashes with an anthropic route", name)
			}
		}
		if r.Classifier.Model == "" {
			return fmt.Errorf("router %q: classifier.model is required", name)
		}
		if r.Classifier.TimeoutMS < 0 {
			return fmt.Errorf("router %q: classifier.timeout_ms must be >= 0", name)
		}
		if r.Classifier.Auth != nil {
			if err := validateAuth("router "+name, r.Classifier.Auth); err != nil {
				return err
			}
			if r.Classifier.Auth.Type != "bearer" {
				return fmt.Errorf("router %q: classifier auth must be bearer", name)
			}
		}
		if len(r.Tiers) == 0 {
			return fmt.Errorf("router %q: tiers is empty", name)
		}
		tier := make(map[string]bool, len(r.Tiers))
		for _, t := range r.Tiers {
			if tier[t] {
				return fmt.Errorf("router %q: tier %q listed twice", name, t)
			}
			tier[t] = true
			if !c.routable(t) {
				return fmt.Errorf("router %q: tier %q is not a model, alias or anthropic route", name, t)
			}
		}
		if r.OnError != "" && !tier[r.OnError] {
			return fmt.Errorf("router %q: on_error %q is not one of its tiers", name, r.OnError)
		}
		if len(r.Questions) == 0 || len(r.Questions) > MaxRouterQuestions {
			return fmt.Errorf("router %q: needs 1 to %d questions", name, MaxRouterQuestions)
		}
		for qn, q := range r.Questions {
			if strings.TrimSpace(q.Instructions) == "" {
				return fmt.Errorf("router %q: question %q: instructions is required", name, qn)
			}
			if !tier[q.EscalateTo] {
				return fmt.Errorf("router %q: question %q: escalate_to %q is not one of its tiers", name, qn, q.EscalateTo)
			}
			if q.Threshold <= 0 || q.Threshold > 1 {
				return fmt.Errorf("router %q: question %q: threshold must be in (0,1]", name, qn)
			}
		}
		if r.MaxStateChars < 0 || r.CacheEntries < 0 {
			return fmt.Errorf("router %q: max_state_chars and cache_entries must be >= 0", name)
		}
		if r.CacheTTL != "" {
			if _, err := time.ParseDuration(r.CacheTTL); err != nil {
				return fmt.Errorf("router %q: cache_ttl: %w", name, err)
			}
		}
	}
	return nil
}

// routable reports whether name is a model, an alias to one, or an anthropic
// route — anything a router may hand a request to.
func (c *Config) routable(name string) bool {
	if _, ok := c.Models[name]; ok {
		return true
	}
	if target, ok := c.Aliases[name]; ok {
		_, isRouter := c.Routers[target]
		return !isRouter
	}
	if c.Anthropic != nil {
		if _, ok := c.Anthropic.Routes[name]; ok {
			return true
		}
	}
	return false
}

func (c *Config) anyDiscover() bool {
	for _, p := range c.Providers {
		if p.Discover {
			return true
		}
	}
	return false
}
