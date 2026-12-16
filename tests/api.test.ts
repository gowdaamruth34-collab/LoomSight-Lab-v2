import assert from 'node:assert/strict';
import test from 'node:test';
import { apiFetch } from '../src/utils/api.ts';

test('retries a GET after a network failure', async () => {
  const originalFetch = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = (async () => {
    calls += 1;
    if (calls === 1) throw new TypeError('network failure');
    return new Response('ok', { status: 200 });
  }) as typeof fetch;

  try {
    const response = await apiFetch('/api/health');
    assert.equal(response.status, 200);
    assert.equal(calls, 2);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('does not retry a POST after a network failure', async () => {
  const originalFetch = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = (async () => {
    calls += 1;
    throw new TypeError('network failure');
  }) as typeof fetch;

  try {
    await assert.rejects(
      apiFetch('/api/sessions', { method: 'POST' }),
      /network failure/
    );
    assert.equal(calls, 1);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
