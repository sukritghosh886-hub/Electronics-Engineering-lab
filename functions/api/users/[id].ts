import {methodNotAllowed, readUser} from '../../_lib/d1-api.ts';
import type {PagesContext} from '../../_lib/d1-api.ts';

export const onRequestGet = (context: PagesContext): Promise<Response> => readUser(context);

export const onRequest = (): Response => methodNotAllowed();
