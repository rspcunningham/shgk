// Which questions have an English version, for the map's filter: one bit for
// every id, lowest bit of each byte first, set where there is a translation.
//
//     GET /api/translated  ->  56 KB of bits
//
// Working it out takes a few seconds, so Vercel's network keeps the answer for
// an hour, and after that goes on giving the old one while it fetches the new.
import { translated } from "./_dataset.js";

export async function GET() {
  try {
    return new Response(await translated(), {
      headers: {
        "Content-Type": "application/octet-stream",
        "Cache-Control": "public, s-maxage=3600, stale-while-revalidate=86400",
      },
    });
  } catch (error) {
    return Response.json({ error: error.message }, { status: 502 });
  }
}
