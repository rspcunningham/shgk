// The map's search. It runs on a server because it holds the OpenRouter key,
// which a page cannot. Given words, it asks a model which concepts match them and
// answers with their numbers. analysis/plot.py asks the same question the same way.
//
//     GET /api/search?q=sports  ->  {"concepts": [22, 65, ...]}
//
// Needs OPENROUTER_API_KEY in the environment.
import concepts from "../data/concepts.json" with { type: "json" };

const MODEL = "meta/muse-ember-1.1:free";
const LONGEST = 200;
const INSTRUCTIONS = `\
You are given a list of concepts, one per line as "number | name | description", \
found in questions from the Russian quiz game «Что? Где? Когда?», and a request \
in plain words. Return the numbers of every concept that matches the request, \
including narrower concepts that fall under it: for "sports", also football and \
the Olympics. Leave out concepts that are only loosely related. Return an empty \
list if none match.`;
const LISTED = concepts.map((c) => `${c.id} | ${c.name} | ${c.description}`).join("\n");
const KNOWN = new Set(concepts.map((c) => c.id));
const ANSWER = {
  type: "json_schema",
  json_schema: {
    name: "Matches",
    strict: true,
    schema: {
      type: "object",
      properties: { concepts: { type: "array", items: { type: "integer" } } },
      required: ["concepts"],
      additionalProperties: false,
    },
  },
};

export async function GET(request) {
  const query = new URL(request.url).searchParams.get("q")?.trim();
  if (!query || query.length > LONGEST) {
    return Response.json({ error: `Give 1 to ${LONGEST} characters as q.` }, { status: 400 });
  }
  const answered = await fetch("https://openrouter.ai/api/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${process.env.OPENROUTER_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: MODEL,
      messages: [
        { role: "system", content: INSTRUCTIONS },
        { role: "user", content: `Concepts:\n${LISTED}\n\nRequest: ${query}` },
      ],
      response_format: ANSWER,
      // Left to itself the model reasons for over two minutes; this takes seconds
      // and picks much the same concepts.
      reasoning: { effort: "low" },
    }),
  });
  if (!answered.ok) {
    return Response.json({ error: `OpenRouter answered ${answered.status}` }, { status: 502 });
  }
  try {
    const { choices } = await answered.json();
    const chosen = JSON.parse(choices[0].message.content).concepts;
    return Response.json({ concepts: chosen.filter((number) => KNOWN.has(number)) });
  } catch {
    return Response.json({ error: "The model's answer could not be read." }, { status: 502 });
  }
}
