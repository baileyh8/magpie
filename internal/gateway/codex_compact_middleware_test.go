package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/yetone/magpie/internal/gwmw"
	"github.com/yetone/magpie/internal/provider"
)

const compactSignatureHistory = `{"model":"fake/m1","stream":true,"input":[{"type":"message","role":"user","content":"Synthetic calculator fixture."},{"type":"function_call","id":"fc_fixture","call_id":"call_fixture","name":"read_fixture","arguments":"{\"extra_content\":\"business data\"}","extra_content":{"google":{"thought_signature":"synthetic-signature"}}},{"type":"function_call_output","call_id":"call_fixture","output":"synthetic tool result"},{"type":"compaction_trigger"}]}`

func compactCleaner(t *testing.T) {
	t.Helper()
	src, err := os.ReadFile("testdata/codex-compaction-clean.middleware.mjs")
	if err != nil {
		t.Fatal(err)
	}
	onMiddleware(t, string(src))
}

func TestCompactionMiddlewareOfficialSummaryCopy(t *testing.T) {
	up := setup(t, provider.Responses, &fake{t: t})
	var mu sync.Mutex
	var sent [][]byte
	chatgpt(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" {
			io.WriteString(w, `{"models":[]}`)
			return
		}
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		sent = append(sent, append([]byte(nil), b...))
		mu.Unlock()
		if bytes.Contains(b, []byte(`"extra_content":{"google"`)) {
			w.WriteHeader(400)
			io.WriteString(w, `{"error":{"message":"Unknown parameter: input[1].extra_content","type":"invalid_request_error"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, summaryReply)
	})
	codexSignedIn(t)
	if err := provider.Save(provider.Provider{ID: "codex", Models: []string{"gpt-5.5"}}); err != nil {
		t.Fatal(err)
	}
	if err := provider.Save(provider.Provider{ID: "fake", Name: "Fake", Key: "fixture-key", Models: []string{"m1"}, Responses: up.URL + "/v1"}); err != nil {
		t.Fatal(err)
	}
	compactCleaner(t)
	if err := provider.SetCodexCompactModel("codex/gpt-5.5"); err != nil {
		t.Fatal(err)
	}
	original := []byte(compactSignatureHistory)
	before := append([]byte(nil), original...)
	code, reply := codexPost(t, string(original))
	if code != 200 || !strings.Contains(compactedText(t, reply), "SUMMARY") {
		t.Fatalf("summary status=%d reply=%s", code, reply)
	}
	if !bytes.Equal(original, before) {
		t.Fatal("source history changed")
	}
	mu.Lock()
	defer mu.Unlock()
	if len(sent) != 1 || bytes.Contains(sent[0], []byte(`"extra_content":{"google"`)) {
		t.Fatalf("official copy was not cleaned; calls=%d", len(sent))
	}
	if !bytes.Contains(sent[0], []byte(`business data`)) || !bytes.Contains(original, []byte(`synthetic-signature`)) {
		t.Fatal("business argument or original signature lost")
	}
}

func TestCompactionMiddlewareNativeCompactCopy(t *testing.T) {
	setup(t, provider.Responses, &fake{t: t})
	var sent []byte
	chatgpt(t, func(w http.ResponseWriter, r *http.Request) {
		sent, _ = io.ReadAll(r.Body)
		if bytes.Contains(sent, []byte(`"extra_content":{"google"`)) {
			w.WriteHeader(400)
			io.WriteString(w, `{"error":{"message":"Unknown parameter: extra_content"}}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"resp_compact","object":"response.compaction","output":[{"type":"compaction","encrypted_content":"synthetic-seal"}],"usage":{"input_tokens":3,"output_tokens":1,"total_tokens":4}}`)
	})
	compactCleaner(t)
	body := strings.Replace(compactSignatureHistory, `"fake/m1"`, `"gpt-5.5"`, 1)
	body = strings.Replace(body, `,{"type":"compaction_trigger"}`, "", 1)
	req := httptest.NewRequest("POST", CodexPath+"/responses/compact", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer chatgpt-token")
	req.Header.Set("chatgpt-account-id", "acct-1")
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, req)
	if rec.Code != 200 || bytes.Contains(sent, []byte(`"extra_content":{"google"`)) {
		t.Fatalf("native status=%d reply=%s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(body, "synthetic-signature") {
		t.Fatal("original signature lost")
	}
}

func TestCompactionMiddlewareOtherProviderUntouched(t *testing.T) {
	f := &fake{t: t, reply: summaryReply}
	setup(t, provider.Responses, f)
	compactCleaner(t)
	code, reply := codexPost(t, compactSignatureHistory)
	if code != 200 {
		t.Fatalf("status=%d reply=%s", code, reply)
	}
	if !strings.Contains(string(f.got), "synthetic-signature") {
		t.Fatal("another provider lost its signature")
	}
}

// A successful summary is not enough: the same retained history must still
// carry its vendor signature on a later ordinary tool continuation.
func TestCompactionMiddlewareRetainedHistoryContinuesWithSignature(t *testing.T) {
	f := &fake{t: t, reply: summaryReply}
	setup(t, provider.Responses, f)
	compactCleaner(t)
	code, reply := codexPost(t, compactSignatureHistory)
	if code != 200 || !strings.Contains(compactedText(t, reply), "SUMMARY") {
		t.Fatalf("compaction status=%d reply=%s", code, reply)
	}
	var request map[string]json.RawMessage
	if err := json.Unmarshal([]byte(compactSignatureHistory), &request); err != nil {
		t.Fatal(err)
	}
	var input []json.RawMessage
	if err := json.Unmarshal(request["input"], &input); err != nil {
		t.Fatal(err)
	}
	// Remove only the trigger, retaining the signed tool exchange verbatim.
	input = input[:len(input)-1]
	request["input"], _ = json.Marshal(input)
	// Caller metadata must not grant an ordinary request compact privileges.
	request["kind"] = json.RawMessage(`"compact"`)
	body, _ := json.Marshal(request)
	code, reply = codexPost(t, string(body))
	if code != 200 {
		t.Fatalf("continuation status=%d reply=%s", code, reply)
	}
	if !strings.Contains(string(f.got), `"thought_signature":"synthetic-signature"`) ||
		!strings.Contains(string(f.got), `"call_id":"call_fixture"`) ||
		!strings.Contains(string(f.got), `synthetic tool result`) {
		t.Fatal("ordinary continuation lost its original signature, call ID or tool result")
	}
}

// The API-key native compaction request never starts a subscription's run.
func TestCompactionMiddlewareAPIKeyNativeUntouched(t *testing.T) {
	setup(t, provider.Responses, &fake{t: t})
	var sent []byte
	up := chatgpt(t, func(w http.ResponseWriter, r *http.Request) {
		sent, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"resp_compact","object":"response.compaction","output":[{"type":"compaction","encrypted_content":"synthetic-seal"}]}`)
	})
	was := codexAPIBase
	codexAPIBase = up.URL + "/v1"
	t.Cleanup(func() { codexAPIBase = was })
	compactCleaner(t)
	probe := &compactRunProbe{}
	t.Cleanup(gwmw.Use(probe))
	body := strings.Replace(compactSignatureHistory, `"fake/m1"`, `"gpt-5.5"`, 1)
	body = strings.Replace(body, `,{"type":"compaction_trigger"}`, "", 1)
	req := httptest.NewRequest("POST", CodexPath+"/responses/compact", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer sk-fixture")
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, req)
	if rec.Code != 200 || !bytes.Contains(sent, []byte(`"thought_signature":"synthetic-signature"`)) || len(probe.runs) != 0 {
		t.Fatalf("API-key compact status=%d signature=%v middleware runs=%d", rec.Code, bytes.Contains(sent, []byte(`"thought_signature":"synthetic-signature"`)), len(probe.runs))
	}
}

// Each ask begins a distinct provider-only chain. It cannot inherit the
// enclosing request's runs or apply one provider's copy to another.
type compactRunProbe struct{ runs []*compactProbeRun }
type compactProbeRun struct {
	info                                       gwmw.Info
	tried, requested, wrapped, accounts, ended int
}

func (p *compactRunProbe) Begin(info gwmw.Info) gwmw.Run {
	r := &compactProbeRun{info: info}
	p.runs = append(p.runs, r)
	return r
}
func (r *compactProbeRun) Request(body []byte) ([]byte, *gwmw.Reject) {
	r.requested++
	return body, nil
}
func (r *compactProbeRun) Wrap(w http.ResponseWriter) (http.ResponseWriter, func()) {
	r.wrapped++
	return w, func() {}
}
func (r *compactProbeRun) Account(gwmw.Account) (bool, string) { r.accounts++; return true, "probe" }
func (r *compactProbeRun) Tried(body []byte, to gwmw.To) []byte {
	r.tried++
	return append(append([]byte(nil), body...), to.ID...)
}
func (r *compactProbeRun) End() { r.ended++ }

func TestCompactionMiddlewareProviderOnlyLifecycle(t *testing.T) {
	withoutMiddleware(t)
	probe := &compactRunProbe{}
	t.Cleanup(gwmw.Use(probe))
	inherited := &compactProbeRun{}
	ctx := context.WithValue(t.Context(), triedKey{}, mwRuns{tried: []gwmw.Tried{inherited}, accounts: []gwmw.Accounts{inherited}})
	req := httptest.NewRequest("POST", "/v1/responses", nil).WithContext(ctx)
	body := []byte(`{"model":"m1","input":[]}`)
	p := provider.Provider{ID: "a", Account: &provider.Account{Agent: "codex"}}
	q := provider.Provider{ID: "b"}
	for range 2 {
		r, done := compactionMiddleware(req, body)
		if got := triedOn(r.Context(), p, "m1", body); !bytes.Equal(got, append(append([]byte(nil), body...), 'a')) {
			t.Errorf("first provider got %q", got)
		}
		if got := triedOn(r.Context(), q, "m1", body); !bytes.Equal(got, append(append([]byte(nil), body...), 'b')) {
			t.Errorf("second provider got %q", got)
		}
		if by := accountSkipped(r.Context(), p, "m1"); by != "" {
			t.Errorf("an account hook ran: %q", by)
		}
		done()
	}
	if len(probe.runs) != 2 || probe.runs[0] == probe.runs[1] || inherited.tried != 0 || inherited.accounts != 0 {
		t.Fatalf("wrong lifecycle runs=%d inherited=%+v", len(probe.runs), inherited)
	}
	for _, run := range probe.runs {
		if run.info.Kind != KindCompact || run.info.Protocol != "responses" || run.tried != 2 || run.requested != 0 || run.wrapped != 0 || run.accounts != 0 || run.ended != 1 {
			t.Errorf("unexpected run: %+v", run)
		}
	}
}
