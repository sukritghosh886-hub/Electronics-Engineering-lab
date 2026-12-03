export interface D1Result<Row> {
  results: Row[];
}

export interface D1Statement {
  bind(...values: unknown[]): D1Statement;
  first<Row>(): Promise<Row | null>;
  all<Row>(): Promise<D1Result<Row>>;
  run(): Promise<unknown>;
}

export interface D1Database {
  prepare(query: string): D1Statement;
}

export interface D1Env {
  DB: D1Database;
}

export interface PagesContext {
  request: Request;
  env: D1Env;
  params: Record<string, string>;
}

interface UserRow {
  id: string;
  name: string;
  email: string;
  created_at: string;
}

interface ChatRow {
  id: string;
  user_id: string;
  role: 'user' | 'assistant';
  content: string;
  created_at: string;
}

type JsonObject = Record<string, unknown>;

function jsonResponse(body: unknown, status = 200): Response {
  return Response.json(body, {
    status,
    headers: {'Cache-Control': 'no-store'},
  });
}

async function readJsonObject(
  request: Request,
  maxBytes: number,
): Promise<{value: JsonObject} | {error: Response}> {
  try {
    const text = await request.text();
    if (new TextEncoder().encode(text).byteLength > maxBytes) {
      return {error: jsonResponse({error: 'Request body is too large'}, 413)};
    }

    const value: unknown = JSON.parse(text);
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return {error: jsonResponse({error: 'Request body must be a JSON object'}, 400)};
    }
    return {value: value as JsonObject};
  } catch {
    return {error: jsonResponse({error: 'Request body must contain valid JSON'}, 400)};
  }
}

function isSafeId(value: string): boolean {
  return /^[a-zA-Z0-9_-]{1,80}$/.test(value);
}

function databaseError(label: string, error: unknown): Response {
  console.error(label, error);
  return jsonResponse({error: 'A database error occurred'}, 500);
}

export async function createUser({request, env}: PagesContext): Promise<Response> {
  const parsed = await readJsonObject(request, 8 * 1024);
  if ('error' in parsed) return parsed.error;

  const name = typeof parsed.value.name === 'string' ? parsed.value.name.trim() : '';
  const email =
    typeof parsed.value.email === 'string' ? parsed.value.email.trim().toLowerCase() : '';
  if (!name || name.length > 120) {
    return jsonResponse({error: 'Name must be between 1 and 120 characters'}, 400);
  }
  if (email.length > 254 || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    return jsonResponse({error: 'A valid email address is required'}, 400);
  }

  try {
    const existing = await env.DB.prepare('SELECT id FROM users WHERE email = ?')
      .bind(email)
      .first<{id: string}>();
    if (existing) return jsonResponse({error: 'A user with this email already exists'}, 409);

    const user: UserRow = {
      id: crypto.randomUUID(),
      name,
      email,
      created_at: new Date().toISOString(),
    };
    await env.DB.prepare(
      'INSERT INTO users (id, name, email, created_at) VALUES (?, ?, ?, ?)',
    )
      .bind(user.id, user.name, user.email, user.created_at)
      .run();

    return jsonResponse({user}, 201);
  } catch (error) {
    if (error instanceof Error && error.message.includes('UNIQUE constraint failed')) {
      return jsonResponse({error: 'A user with this email already exists'}, 409);
    }
    return databaseError('Failed to create user', error);
  }
}

export async function readUser({env, params}: PagesContext): Promise<Response> {
  const id = params.id ?? '';
  if (!isSafeId(id)) return jsonResponse({error: 'Invalid user id'}, 400);

  try {
    const user = await env.DB.prepare(
      'SELECT id, name, email, created_at FROM users WHERE id = ?',
    )
      .bind(id)
      .first<UserRow>();
    if (!user) return jsonResponse({error: 'User not found'}, 404);
    return jsonResponse({user});
  } catch (error) {
    return databaseError('Failed to read user', error);
  }
}

export async function saveChat({request, env}: PagesContext): Promise<Response> {
  const parsed = await readJsonObject(request, 48 * 1024);
  if ('error' in parsed) return parsed.error;

  const rawUserId = parsed.value.userId ?? parsed.value.user_id;
  const userId = typeof rawUserId === 'string' ? rawUserId : '';
  const role = parsed.value.role;
  const content = parsed.value.content;
  if (!isSafeId(userId)) return jsonResponse({error: 'A valid userId is required'}, 400);
  if (role !== 'user' && role !== 'assistant') {
    return jsonResponse({error: 'Role must be "user" or "assistant"'}, 400);
  }
  if (typeof content !== 'string' || !content.trim() || content.length > 10_000) {
    return jsonResponse({error: 'Content must be between 1 and 10000 characters'}, 400);
  }

  try {
    const user = await env.DB.prepare('SELECT id FROM users WHERE id = ?')
      .bind(userId)
      .first<{id: string}>();
    if (!user) return jsonResponse({error: 'User not found'}, 404);

    const chat: ChatRow = {
      id: crypto.randomUUID(),
      user_id: userId,
      role,
      content,
      created_at: new Date().toISOString(),
    };
    await env.DB.prepare(
      'INSERT INTO chat_history (id, user_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)',
    )
      .bind(chat.id, chat.user_id, chat.role, chat.content, chat.created_at)
      .run();

    return jsonResponse({chat}, 201);
  } catch (error) {
    return databaseError('Failed to save chat', error);
  }
}

export async function readChats({request, env}: PagesContext): Promise<Response> {
  const url = new URL(request.url);
  const userId = url.searchParams.get('user_id') ?? url.searchParams.get('userId') ?? '';
  const rawLimit = url.searchParams.get('limit');
  const limit = rawLimit === null ? 50 : Number(rawLimit);
  if (!isSafeId(userId)) return jsonResponse({error: 'A valid user_id is required'}, 400);
  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    return jsonResponse({error: 'Limit must be an integer between 1 and 100'}, 400);
  }

  try {
    const user = await env.DB.prepare('SELECT id FROM users WHERE id = ?')
      .bind(userId)
      .first<{id: string}>();
    if (!user) return jsonResponse({error: 'User not found'}, 404);

    const result = await env.DB.prepare(
      'SELECT id, user_id, role, content, created_at FROM chat_history WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT ?',
    )
      .bind(userId, limit)
      .all<ChatRow>();
    return jsonResponse({chats: result.results.reverse()});
  } catch (error) {
    return databaseError('Failed to read chats', error);
  }
}

export function methodNotAllowed(): Response {
  return jsonResponse({error: 'Method not allowed'}, 405);
}
