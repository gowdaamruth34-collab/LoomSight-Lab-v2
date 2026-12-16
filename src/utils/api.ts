export async function apiFetch(
  input: RequestInfo | URL,
  init?: RequestInit,
  retries = 2
): Promise<Response> {
  const method = (
    init?.method ??
    (typeof Request !== 'undefined' && input instanceof Request
      ? input.method
      : 'GET')
  ).toUpperCase();
  const retryable = method === 'GET' || method === 'HEAD';
  const retryLimit = retryable && Number.isFinite(retries)
    ? Math.max(0, Math.floor(retries))
    : 0;
  let lastError: unknown;
  for (let attempt = 0; attempt <= retryLimit; attempt++) {
    try {
      return await fetch(input, init);
    } catch (err) {
      lastError = err;
      const isNetworkErr =
        err instanceof TypeError ||
        (err instanceof Error && /failed to fetch|network/i.test(err.message));
      if (!isNetworkErr || attempt === retryLimit) {
        throw err;
      }
      await new Promise((resolve) => setTimeout(resolve, 350 * (attempt + 1)));
    }
  }
  throw lastError;
}
