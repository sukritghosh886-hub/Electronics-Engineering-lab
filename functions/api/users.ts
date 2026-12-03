import {createUser, methodNotAllowed} from '../_lib/d1-api.ts';
import type {PagesContext} from '../_lib/d1-api.ts';

export const onRequestPost = (context: PagesContext): Promise<Response> => createUser(context);

export const onRequest = (): Response => methodNotAllowed();
