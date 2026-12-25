// Modelul rulează aici, pe un fir separat, ca pagina să nu se blocheze.
import {
  AutoModelForCausalLM, AutoTokenizer, InterruptableStoppingCriteria, Tensor, TextStreamer, env,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';

const EOT = 0, USER = 1, ASSISTANT = 2;
const CONTEXT = 1024;

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.useBrowserCache = false; // modelul e păstrat de service worker
env.localModelPath = new URL('./', self.location.href).pathname;

let tokenizer = null;
let model = null;
const stopper = new InterruptableStoppingCriteria();

async function load(dtype) {
  tokenizer = await AutoTokenizer.from_pretrained('model');
  const devices = [];
  if (self.navigator.gpu && await self.navigator.gpu.requestAdapter().catch(() => null)) devices.push('webgpu');
  devices.push('wasm');
  let lastError = null;
  for (const device of devices) {
    try {
      model = await AutoModelForCausalLM.from_pretrained('model', { dtype, device });
      await run([USER, ...encode('Salut'), ASSISTANT], { maxNew: 1, temperature: 0.1 }); // încălzire
      self.postMessage({ type: 'ready', device });
      return;
    } catch (e) {
      lastError = e;
      console.warn(device, e);
    }
  }
  throw lastError;
}

const encode = (text) => tokenizer.encode(text.normalize('NFC').replace(/ş/g, 'ș').replace(/ţ/g, 'ț').replace(/Ş/g, 'Ș').replace(/Ţ/g, 'Ț'), { add_special_tokens: false });

function chatIds(messages, maxNew) {
  const turns = messages.map((m) => [m.role === 'user' ? USER : ASSISTANT, ...encode(m.content)]);
  const budget = CONTEXT - maxNew - 1;
  let ids = turns[turns.length - 1].slice(0, budget);
  // păstrăm atâtea schimburi anterioare (întrebare + răspuns) câte încap
  for (let i = turns.length - 3; i >= 0; i -= 2) {
    const pair = [...turns[i], ...turns[i + 1]];
    if (ids.length + pair.length > budget) break;
    ids = [...pair, ...ids];
  }
  return [...ids, ASSISTANT];
}

async function run(ids, { maxNew, temperature }, onText) {
  const data = BigInt64Array.from(ids, (x) => BigInt(x));
  const input_ids = new Tensor('int64', data, [1, ids.length]);
  const attention_mask = new Tensor('int64', new BigInt64Array(ids.length).fill(1n), [1, ids.length]);
  let tokens = 0, first = 0;
  const streamer = onText && new TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: onText,
    token_callback_function: () => { tokens += 1; if (!first) first = performance.now(); },
  });
  await model.generate({
    input_ids, attention_mask, streamer,
    max_new_tokens: Math.min(maxNew, CONTEXT - ids.length),
    do_sample: temperature > 0.15,
    temperature, top_k: 40, repetition_penalty: 1.15,
    eos_token_id: [EOT, USER],
    stopping_criteria: stopper,
  });
  return { tokens, speed: tokens > 1 ? ((tokens - 1) * 1000) / Math.max(performance.now() - first, 1) : 0 };
}

let queue = Promise.resolve(); // o singură generare în același timp

async function generate(data) {
  stopper.reset();
  const ids = data.mode === 'chat' ? chatIds(data.messages, data.params.maxNew) : encode(data.text).slice(-(CONTEXT - data.params.maxNew));
  const stats = await run(ids, data.params, (text) => self.postMessage({ type: 'token', id: data.id, text }));
  self.postMessage({ type: 'done', id: data.id, ...stats });
}

self.onmessage = ({ data }) => {
  const fail = (e) => self.postMessage({ type: 'error', id: data.id, message: String(e?.message || e) });
  if (data.type === 'load') queue = queue.then(() => load(data.dtype)).catch(fail);
  else if (data.type === 'stop') stopper.interrupt();
  else if (data.type === 'generate') queue = queue.then(() => generate(data)).catch(fail);
};
