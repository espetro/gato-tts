import { json } from "@sveltejs/kit";
import type { RequestHandler } from "./$types";
import { statsCounts } from "$lib/server/db";

export const GET: RequestHandler = () => json({ ok: true, counts: statsCounts() });
