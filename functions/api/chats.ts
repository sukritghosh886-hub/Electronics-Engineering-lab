import {methodNotAllowed, readChats, saveChat} from '../_lib/d1-api.ts';
import type {PagesContext} from '../_lib/d1-api.ts';

export const onRequestPost = (context: PagesContext): Promise<Response> => saveChat(context);
export const onRequestGet = (context: PagesContext): Promise<Response> => readChats(context);

export const onRequest = (): Response => methodNotAllowed();
