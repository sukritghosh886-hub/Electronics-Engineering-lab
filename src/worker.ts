import {
  createUser,
  methodNotAllowed,
  readChats,
  readUser,
  saveChat,
} from '../functions/_lib/d1-api.ts';
import type {D1Env, PagesContext} from '../functions/_lib/d1-api.ts';

interface WorkerEnv extends D1Env {
  ASSETS: {fetch(request: Request): Promise<Response>};
}

function apiContext(request: Request, env: WorkerEnv, id = ''): PagesContext {
  return {request, env, params: {id}};
}

export default {
  async fetch(request: Request, env: WorkerEnv): Promise<Response> {
    const url = new URL(request.url);
    const {pathname} = url;

    if (pathname === '/api/users') {
      return request.method === 'POST'
        ? createUser(apiContext(request, env))
        : methodNotAllowed();
    }
    if (pathname === '/api/chats') {
      if (request.method === 'POST') return saveChat(apiContext(request, env));
      if (request.method === 'GET') return readChats(apiContext(request, env));
      return methodNotAllowed();
    }

    const userMatch = pathname.match(/^\/api\/users\/([^/]+)$/);
    if (userMatch) {
      if (request.method !== 'GET') return methodNotAllowed();
      let id: string;
      try {
        id = decodeURIComponent(userMatch[1]);
      } catch {
        return Response.json({error: 'Invalid user id'}, {status: 400});
      }
      return readUser(apiContext(request, env, id));
    }

    return env.ASSETS.fetch(request);
  },
};
