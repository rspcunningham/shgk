// The published dataset, read where it lies on Hugging Face and never downloaded.
// The file is 1.5 GB, nearly all of it embeddings. Its footer says where each
// block of about 4,000 questions is, and the text of one block is about 1 MB,
// so a question costs one small read.
//
// With HF_TOKEN in the environment the reads are counted against that account
// and not against an address shared with every other site Vercel hosts.
import { decompress } from "fzstd";
import { parquetMetadataAsync, parquetReadObjects } from "hyparquet";

const FILE = "https://huggingface.co/datasets/rspcunningham/shgk/resolve";
const NAME = "questions.parquet";
// How long a copy is trusted before Hugging Face is asked whether a newer one is out.
const TRUSTED = 5 * 60 * 1000;
// How many blocks stay decoded, most recently read last. Each takes about 4 MB.
const HELD = 16;
const ENGLISH = new Set(["translated", "adapted"]);
const compressors = { ZSTD: (packed, length) => decompress(packed, new Uint8Array(length)) };

/** Ask Hugging Face, and give up after ten seconds so a stalled read holds nothing open. */
function ask(address, options = {}) {
  const token = process.env.HF_TOKEN;
  return fetch(address, {
    ...options,
    headers: { ...options.headers, ...(token && { Authorization: `Bearer ${token}` }) },
    signal: AbortSignal.timeout(10_000),
  });
}

/**
 * The published file as it stands: its footer, and which ids each block holds.
 * Every read names the commit, so a publish part-way through cannot mix two versions.
 */
async function opened() {
  const found = await ask(`${FILE}/main/${NAME}`, { method: "HEAD", redirect: "manual" });
  const commit = found.headers.get("x-repo-commit");
  const contents = found.headers.get("x-linked-etag");
  const bytes = Number(found.headers.get("x-linked-size"));
  if (!commit || !contents || !bytes) throw new Error(`Hugging Face answered ${found.status}`);
  // A commit that leaves the data alone, such as an edit to the dataset card, changes nothing here.
  if (contents === open?.contents) return open;

  const file = {
    byteLength: bytes,
    async slice(start, end = bytes) {
      const part = await ask(`${FILE}/${commit}/${NAME}`, {
        headers: { Range: `bytes=${start}-${end - 1}` },
      });
      if (part.status !== 206) throw new Error(`Hugging Face answered ${part.status}`);
      return part.arrayBuffer();
    },
  };
  const metadata = await parquetMetadataAsync(file, { initialFetchSize: 1 << 20 });
  const named = (group, name) => group.columns.find((c) => c.meta_data.path_in_schema[0] === name);
  let first = 0;
  const blocks = metadata.row_groups.map((group) => {
    const ids = named(group, "id").meta_data.statistics;
    const block = {
      first,
      end: first + Number(group.num_rows),
      least: Number(ids.min_value),
      most: Number(ids.max_value),
    };
    first = block.end;
    return block;
  });
  const columns = metadata.row_groups[0].columns
    .map((column) => column.meta_data.path_in_schema[0])
    .filter((name, index, names) => name !== "embedding" && names.indexOf(name) === index);
  return { contents, file, metadata, blocks, columns, held: new Map(), flags: null };
}

let open = null;
let checked = 0;
let checking = null;

/** The file as last opened, looked at again once it has gone unchecked for a while. */
function dataset() {
  if (open && Date.now() - checked < TRUSTED) return open;
  checking ??= opened()
    .then(
      (found) => (open = found),
      (error) => {
        // A copy already open still answers: its commit stays on Hugging Face.
        if (!open) throw error;
        return open;
      },
    )
    .finally(() => {
      checked = Date.now();
      checking = null;
    });
  return checking;
}

/** Some columns of one block, a row at a time. */
function rows({ file, metadata }, block, columns) {
  return parquetReadObjects({
    file, metadata, columns, compressors, rowStart: block.first, rowEnd: block.end,
  });
}

/** Every column but the embedding of the question with an id, or null if there is none. */
export async function question(id) {
  const found = await dataset();
  const block = found.blocks.find(({ least, most }) => id >= least && id <= most);
  if (!block) return null;
  let decoded = found.held.get(block);
  found.held.delete(block);
  decoded ??= rows(found, block, found.columns).then((read) => new Map(read.map((row) => {
    // Whole numbers come out of the file as BigInt, which JSON has no way to write.
    for (const [name, value] of Object.entries(row)) {
      if (typeof value === "bigint") row[name] = Number(value);
    }
    return [row.id, row];
  })));
  found.held.set(block, decoded);
  if (found.held.size > HELD) found.held.delete(found.held.keys().next().value);
  try {
    return (await decoded).get(id) ?? null;
  } catch (error) {
    found.held.delete(block);
    throw error;
  }
}

/** One bit for every id up to the largest, set where that question has an English version. */
export async function translated() {
  const found = await dataset();
  found.flags ??= (async () => {
    const bits = new Uint8Array((Math.max(...found.blocks.map((block) => block.most)) >> 3) + 1);
    // Each block is two small reads, far apart in the file. Sixteen blocks are
    // read at a time: every one of them at once would open 186 connections.
    const waiting = found.blocks.values();
    await Promise.all(Array.from({ length: 16 }, async () => {
      for (const block of waiting) {
        for (const row of await rows(found, block, ["id", "translation_status"])) {
          const id = Number(row.id);
          if (ENGLISH.has(row.translation_status)) bits[id >> 3] |= 1 << (id & 7);
        }
      }
    }));
    return bits;
  })();
  try {
    return await found.flags;
  } catch (error) {
    found.flags = null;
    throw error;
  }
}
