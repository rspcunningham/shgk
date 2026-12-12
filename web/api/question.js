// One question from the published dataset, every column but its embedding.
//
//     GET /api/question?id=5  ->  {"id": 5, "question": "...", "answer": "...", ...}
//
// Vercel's network keeps each answer for an hour, so a question asked for again
// in that time, here or by anyone else, does not run this at all.
import { question } from "./_dataset.js";

const KEPT = { "Cache-Control": "public, s-maxage=3600" };

export async function GET(request) {
  const id = Number(new URL(request.url).searchParams.get("id"));
  if (!Number.isInteger(id) || id < 1) {
    return Response.json({ error: "Give a question's number as id." }, { status: 400 });
  }
  try {
    const found = await question(id);
    if (!found) return Response.json({ error: `No question ${id}` }, { status: 404, headers: KEPT });
    return Response.json(found, { headers: KEPT });
  } catch (error) {
    return Response.json({ error: error.message }, { status: 502 });
  }
}
