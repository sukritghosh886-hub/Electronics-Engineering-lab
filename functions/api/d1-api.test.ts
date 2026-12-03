import assert from 'node:assert/strict';
import test from 'node:test';
import {createUser, readChats, readUser, saveChat} from '../_lib/d1-api.ts';
import type {D1Database, D1Result, D1Statement} from '../_lib/d1-api.ts';

interface User {
  id: string;
  name: string;
  email: string;
  created_at: string;
}

interface Chat {
  id: string;
  user_id: string;
  role: 'user' | 'assistant';
  content: string;
  created_at: string;
}

class MemoryDatabase implements D1Database {
  users: User[] = [];
  chats: Chat[] = [];

  prepare(query: string): D1Statement {
    let values: unknown[] = [];
    const statement: D1Statement = {
      bind: (...boundValues) => {
        values = boundValues;
        return statement;
      },
      first: async <Row>() => {
        let result: User | undefined;
        if (query.includes('WHERE email = ?')) {
          result = this.users.find((user) => user.email === values[0]);
        } else if (query.includes('FROM users WHERE id = ?')) {
          result = this.users.find((user) => user.id === values[0]);
        }
        return (result ?? null) as Row | null;
      },
      all: async <Row>() => {
        const [userId, limit] = values as [string, number];
        const results = this.chats
          .filter((chat) => chat.user_id === userId)
          .sort(
            (left, right) =>
              right.created_at.localeCompare(left.created_at) || right.id.localeCompare(left.id),
          )
          .slice(0, limit) as Row[];
        return {results} satisfies D1Result<Row>;
      },
      run: async () => {
        if (query.includes('INSERT INTO users')) {
          const user: User = {
            id: String(values[0]),
            name: String(values[1]),
            email: String(values[2]),
            created_at: String(values[3]),
          };
          if (this.users.some((existing) => existing.email === user.email)) {
            throw new Error('UNIQUE constraint failed: users.email');
          }
          this.users.push(user);
        } else if (query.includes('INSERT INTO chat_history')) {
          const chat: Chat = {
            id: String(values[0]),
            user_id: String(values[1]),
            role: values[2] as Chat['role'],
            content: String(values[3]),
            created_at: String(values[4]),
          };
          this.chats.push(chat);
        }
        return {};
      },
    };
    return statement;
  }
}

function context(
  db: MemoryDatabase,
  path: string,
  method: string,
  body?: unknown,
): {
  request: Request;
  env: {DB: D1Database};
  params: Record<string, string>;
} {
  return {
    request: new Request(`https://example.test${path}`, {
      method,
      headers: body === undefined ? undefined : {'Content-Type': 'application/json'},
      body: body === undefined ? undefined : JSON.stringify(body),
    }),
    env: {DB: db},
    params: {},
  };
}

test('creates a user, rejects duplicate email, and reads the created user', async () => {
  const db = new MemoryDatabase();
  const createContext = context(db, '/api/users', 'POST', {
    name: 'Lab User',
    email: 'LAB@example.test',
  });
  const created = await createUser(createContext);
  assert.equal(created.status, 201);
  const {user} = (await created.json()) as {user: User};
  assert.equal(user.email, 'lab@example.test');

  const duplicate = await createUser(
    context(db, '/api/users', 'POST', {name: 'Another', email: 'lab@example.test'}),
  );
  assert.equal(duplicate.status, 409);

  const readContext = context(db, `/api/users/${user.id}`, 'GET');
  readContext.params.id = user.id;
  const read = await readUser(readContext);
  assert.equal(read.status, 200);
  assert.deepEqual((await read.json()).user, user);
});

test('saves and lists chats for an existing user in chronological order', async () => {
  const db = new MemoryDatabase();
  const created = await createUser(
    context(db, '/api/users', 'POST', {name: 'Lab User', email: 'lab@example.test'}),
  );
  const {user} = (await created.json()) as {user: User};

  const first = await saveChat(
    context(db, '/api/chats', 'POST', {userId: user.id, role: 'user', content: 'Question'}),
  );
  assert.equal(first.status, 201);

  await new Promise((resolve) => setTimeout(resolve, 2));
  const second = await saveChat(
    context(db, '/api/chats', 'POST', {
      user_id: user.id,
      role: 'assistant',
      content: 'Answer',
    }),
  );
  assert.equal(second.status, 201);

  const result = await readChats(context(db, `/api/chats?user_id=${user.id}`, 'GET'));
  assert.equal(result.status, 200);
  const {chats} = (await result.json()) as {chats: Chat[]};
  assert.deepEqual(chats.map((chat) => chat.content), ['Question', 'Answer']);
});

test('rejects invalid chat input without touching the database', async () => {
  const db = new MemoryDatabase();
  const response = await saveChat(
    context(db, '/api/chats', 'POST', {userId: 'not-an-id!', role: 'system', content: ''}),
  );
  assert.equal(response.status, 400);
  assert.equal(db.chats.length, 0);
});
