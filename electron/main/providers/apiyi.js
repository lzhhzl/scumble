// apiyi gateway (https://api.apiyi.com): one key, three image protocol families.
//   Gemini image  -> /v1beta/models/<model>:generateContent (Bearer), copied from gemini.js
//   GPT image     -> /v1/images/edits + /v1/images/generations (b64_json), copied from openai.js
//   FLUX          -> /v1/images/generations (input_image data URLs -> data[0].url download), layout from bfl.js
// familyOf(req) routes by model name. Written from apiyi docs; not yet run live.
"use strict";

const { b64, readError, closestAspect, fetchImage, closestSize, fitPixels } = require("./util");
const { layoutOf, refRoles, countOf, instruction, labelParts } = require("./refs");

const BASE = "https://api.apiyi.com";
const GEMINI_BASE = BASE + "/v1beta/models/";
const IMAGES = BASE + "/v1/images";
const MIME = { png: "image/png", jpeg: "image/jpeg", webp: "image/webp" };
const RATIOS = ["1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"];
const FLUX_PASS = new Set(["steps", "guidance", "safety_tolerance", "output_format", "prompt_upsampling", "aspect_ratio"]);
const STANDARD_SIZES = ["1024x1024", "1536x1024", "1024x1536"];

function familyOf(req) {
    const m = String((req.params && req.params.model) || req.model || "");
    if (/nano-banana|gemini.*image|gemini-3\.[01]-flash|gemini-2\.5-flash-image/.test(m)) return "gemini";
    if (/gpt-image/.test(m)) return "gpt";
    if (/^flux/.test(m)) return "flux";
    return "gpt";
}

// ── Gemini path (from gemini.js; host + Bearer changed) ──
function placed(seq, max) {
    const at = (k) => `contents[0].parts[${seq.length > 1 ? 2 * (k + 1) : 1}]`;
    return layoutOf({ seq: seq.map(([role, i], k) => [role, at(k), i]), max });
}
function geminiLayout(req) {
    const o = req.options || {};
    const first = req.mask && req.kind !== "edit" ? [["crop"], ["mask"]] : [["crop"]];
    return placed([...first, ...refRoles(req).map(([role, i]) => [role, i])], +o.max_images > 0 ? +o.max_images : null);
}
function geminiTextLayout(req) {
    const o = req.options || {};
    return placed(refRoles(req).map(([role, i]) => [role, i]), +o.max_images > 0 ? +o.max_images : null);
}
async function geminiEdit(req, ctx) {
    const p = req.params, o = req.options || {};
    const model = String(p.model || req.model || "gemini-3-pro-image");
    const parts = [];
    const text = req.kind === "text", withRefs = text && (req.references || []).length > 0;
    if (text && !withRefs) {
        parts.push({ text: req.prompt || "" });
    } else {
        const lay = text ? geminiTextLayout(req) : geminiLayout(req);
        if (lay.max != null && countOf(lay) > lay.max) {
            throw new Error(text
                ? `apiyi ${model} takes at most ${lay.max} reference picture${lay.max === 1 ? "" : "s"} for a new image; this run has ${countOf(lay)}: hide reference layers.`
                : `apiyi ${model} takes at most ${lay.max} picture${lay.max === 1 ? "" : "s"}; this run has ${countOf(lay)}: hide reference layers or turn Original off.`);
        }
        parts.push({ text: instruction(req, lay, req.prompt) });
        const labels = labelParts(lay, req.refName);
        const bytesOf = (pic) => (pic.role === "crop" ? req.image : pic.role === "mask" ? req.mask : req.references[pic.ref]);
        lay.pictures.filter((pic) => pic.n != null).sort((a, b) => a.n - b.n).forEach((pic, k) => {
            if (labels.length) parts.push(labels[k]);
            parts.push({ inline_data: { mime_type: "image/png", data: b64(bytesOf(pic)) } });
        });
    }
    const generationConfig = { responseModalities: ["IMAGE"] };
    const imageConfig = {};
    if (req.kind === "text" && req.aspect && (!p.aspect_ratio || p.aspect_ratio === "auto")) imageConfig.aspectRatio = req.aspect;
    if (withRefs && (!p.aspect_ratio || p.aspect_ratio === "auto")) imageConfig.aspectRatio = req.aspect || closestAspect(req.width || 1, req.height || 1, Array.isArray(o.ratios) && o.ratios.length ? o.ratios : RATIOS);
    if (req.kind === "text" && !p.image_size) {
        const long = Math.max(req.width || 0, req.height || 0);
        imageConfig.imageSize = long >= 3072 ? "4K" : long >= 1792 ? "2K" : "1K";
    }
    if (p.aspect_ratio && p.aspect_ratio !== "auto") imageConfig.aspectRatio = p.aspect_ratio;
    if (p.image_size && p.image_size !== "auto") imageConfig.imageSize = p.image_size;
    if (Object.keys(imageConfig).length) generationConfig.imageConfig = imageConfig;
    if (p.thinking_level) {
        const level = String(p.thinking_level);
        generationConfig.thinkingConfig = { thinkingLevel: level.charAt(0).toUpperCase() + level.slice(1).toLowerCase() };
    }
    const body = { contents: [{ role: "user", parts }], generationConfig };
    const r = await ctx.fetch(`${GEMINI_BASE}${encodeURIComponent(model)}:generateContent`, {
        method: "POST", headers: { Authorization: "Bearer " + ctx.key, "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    if (!r.ok) throw new Error(`apiyi ${model}: ${await readError(r, ctx.key)}`);
    const out = await r.json();
    const cand = out.candidates && out.candidates[0];
    const partsOut = (cand && cand.content && cand.content.parts) || [];
    const images = partsOut.filter((x) => x && x.inlineData && x.inlineData.data);
    const img = images.filter((x) => !x.thought).pop() || images.pop();
    if (!img) {
        const why = (cand && cand.finishReason) || (out.promptFeedback && out.promptFeedback.blockReason) || partsOut.filter((x) => !x.thought).map((x) => x.text).filter(Boolean).join(" ").slice(0, 200) || "no image part";
        throw new Error("apiyi: " + why);
    }
    return { bytes: Buffer.from(img.inlineData.data, "base64"), mime: img.inlineData.mimeType || "image/png", seed: undefined, info: { model } };
}

// ── GPT image path (from openai.js; host changed to apiyi) ──
function sizeRules(model) {
    if (/gpt-image-2\.[56]/.test(model)) return { custom: true, step: 16, max: 3840, minPixels: 655360, maxPixels: 8294400, maxRatio: 3 };
    if (/gpt-image-2/.test(model)) return { custom: true, step: 16, max: 2048, minPixels: 0, maxPixels: 8294400, maxRatio: 0 };
    return { custom: false };
}
function sizeFor(model, w, h) {
    const r = sizeRules(model);
    if (!r.custom) return closestSize(w, h, STANDARD_SIZES);
    const [cw, ch] = fitPixels(w, h, r);
    return `${cw}x${ch}`;
}
function common(p, model, body) {
    if (p.aspect_ratio && p.aspect_ratio !== "auto") body.aspect_ratio = p.aspect_ratio;
    if (p.image_size && p.image_size !== "auto") body.size = p.image_size;
    if (p.output_format && p.output_format !== "auto") { body.output_format = p.output_format; body.output_compression = p.output_compression != null ? +p.output_compression : undefined; }
    if (p.background && p.background !== "auto") body.background = p.background;
    if (p.quality && p.quality !== "auto") body.quality = p.quality;
    if (p.moderation && p.moderation !== "auto") body.moderation = p.moderation;
    if (p.complexity && p.complexity !== "auto") body.complexity = p.complexity;
    if (p.input_fidelity && /1\.5|dall/.test(model) && p.input_fidelity !== "auto") body.input_fidelity = p.input_fidelity;
    return body;
}
function gptLayout(req) {
    if (req.kind === "fill" && req.mask) return layoutOf({ seq: [["crop", "image"]], own: [["mask", "mask"]] });
    return layoutOf({ seq: [["crop", "image"], ...refRoles(req).map(([role, i]) => [role, i])] });
}
function gptTextLayout(req) {
    return layoutOf({ seq: refRoles(req).map(([role, i]) => [role, i]), max: 16 });
}
async function postEdits(ctx, model, prompt, pictures, mask, size, extra) {
    const fd = new FormData();
    fd.append("model", model);
    fd.append("prompt", prompt || "");
    for (const [bytes, name] of pictures) fd.append("image[]", new Blob([bytes], { type: "image/png" }), name);
    if (mask) fd.append("mask", new Blob([mask], { type: "image/png" }), "mask.png");
    fd.append("size", size);
    for (const [k, v] of Object.entries(extra)) if (v !== undefined && v !== null && v !== "") fd.append(k, String(v));
    fd.append("n", "1");
    const r = await ctx.fetch(`${IMAGES}/edits`, { method: "POST", headers: { Authorization: "Bearer " + ctx.key }, body: fd });
    if (!r.ok) throw new Error(`apiyi ${model}: ${await readError(r, ctx.key)}`);
    return r.json();
}
function unpack(out, model, size, extra) {
    const item = out.data && out.data[0];
    if (!item) throw new Error("apiyi: no data in the answer");
    if (item.b64_json) return { bytes: Buffer.from(item.b64_json, "base64"), mime: MIME[extra.output_format] || "image/png", info: { model, size, background: extra.background || "auto", output_format: extra.output_format, revised_prompt: item.revised_prompt || null } };
    throw new Error(`apiyi ${model}: no b64_json in the answer`);
}
async function gptEdit(req, ctx) {
    const p = req.params;
    const model = String(p.model || req.model || "gpt-image-2");
    const extra = common(p, model, {});
    const size = sizeFor(model, req.width, req.height);
    const lay = gptLayout(req), n = countOf(lay);
    if (lay.max != null && n > lay.max) throw new Error(`apiyi ${model} takes at most ${lay.max} picture${lay.max === 1 ? "" : "s"}; this run has ${n}: hide reference layers or turn Original off.`);
    const pictures = lay.pictures.filter((pic) => pic.n != null).sort((a, b) => a.n - b.n).map((pic) => {
        const bytes = pic.role === "crop" ? req.image : req.references[pic.ref];
        return [bytes, pic.role === "crop" ? "image.png" : `image-${pic.n}.png`];
    });
    const out = await postEdits(ctx, model, req.prompt, pictures, req.maskAlpha || null, size, extra);
    return unpack(out, model, size, extra);
}
async function gptGenerate(req, ctx) {
    const p = req.params;
    const model = String(p.model || req.model || "gpt-image-2");
    const extra = common(p, model, {});
    const size = sizeFor(model, req.width, req.height);
    const refs = req.references || [];
    if (refs.length > 0) {
        const pictures = refs.map((bytes, i) => [bytes, `image-${i + 1}.png`]);
        const out = await postEdits(ctx, model, req.prompt, pictures, null, size, extra);
        return unpack(out, model, size, extra);
    }
    const body = common(p, model, { model, prompt: req.prompt || "", n: 1, size });
    const r = await ctx.fetch(`${IMAGES}/generations`, { method: "POST", headers: { Authorization: "Bearer " + ctx.key, "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(`apiyi ${model}: ${await readError(r, ctx.key)}`);
    return unpack(await r.json(), model, size, extra);
}

// ── FLUX path (layout from bfl.js; posts /v1/images/generations JSON, downloads url) ──
function fluxMaxOf(model) {
    if (/^flux-2-klein(-|$)/.test(model)) return 4;
    if (/^flux-2-(pro|flex|max)(-|$)/.test(model)) return 8;
    if (/^flux-kontext/.test(model)) return 1;
    return null;
}
function fluxLayout(req) {
    const p = req.params || {}, model = String(p.model || req.model || "flux-2-pro"), max = fluxMaxOf(model);
    if (req.kind === "edit") return layoutOf({ seq: [["crop", "input_image"], ...refRoles(req).map(([role, i], k) => [role, `input_image_${k + 2}`, i])], max });
    return layoutOf({ seq: [["crop", "image"]], drops: "apiyi FLUX has no mask inpaint; use an instruction edit instead" });
}
function fluxTextLayout(req) {
    const p = req.params || {}, model = String(p.model || req.model || "flux-2-pro"), max = fluxMaxOf(model);
    if (max == null) return layoutOf({ drops: "this model takes no reference images for a new image" });
    return layoutOf({ seq: refRoles(req).map(([role, i], k) => [role, k === 0 ? "input_image" : `input_image_${k + 1}`, i]), max });
}
async function fluxEdit(req, ctx) {
    const p = req.params;
    const model = String(p.model || req.model || "flux-2-pro");
    const body = { model, prompt: req.prompt || "", output_format: "png" };
    if (req.seed != null && !p.random_seed) body.seed = req.seed >>> 0;
    const lay = req.kind === "text" ? fluxTextLayout(req) : fluxLayout(req);
    const n = countOf(lay);
    if (lay.max != null && n > lay.max) throw new Error(`apiyi ${model} takes at most ${lay.max} picture${lay.max === 1 ? "" : "s"}${req.kind === "text" ? " for a new image" : ""}; this run has ${n}: hide reference layers${req.kind === "text" ? "" : " or turn Original off"}.`);
    const bytesOf = (pic) => (pic.role === "crop" ? req.image : req.references[pic.ref]);
    for (const pic of lay.pictures.filter((pic) => pic.n != null).sort((a, b) => a.n - b.n)) body[pic.field] = "data:image/png;base64," + b64(bytesOf(pic));
    if (req.width) body.width = req.width;
    if (req.height) body.height = req.height;
    for (const [k, v] of Object.entries(p)) if (FLUX_PASS.has(k) && v !== "" && v != null) body[k] = v;
    return fluxFinish(req, ctx, model, body);
}
async function fluxFinish(req, ctx, model, body) {
    const r = await ctx.fetch(`${IMAGES}/generations`, { method: "POST", headers: { Authorization: "Bearer " + ctx.key, "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(`apiyi ${model}: ${await readError(r, ctx.key)}`);
    const out = await r.json();
    const item = out.data && out.data[0];
    if (!item || !item.url) throw new Error(`apiyi ${model}: no url in the answer`);
    const file = await fetchImage(item.url, ctx.fetch);
    return { bytes: file.bytes, mime: file.mime, seed: req.seed, info: { model } };
}

module.exports = {
    label: "apiyi",
    keyUrl: "https://api.apiyi.com/token",
    keyHint: "sk-... from apiyi.com 控制台",
    wantsAlphaMask: true,
    layout(req) { const f = familyOf(req); return f === "gemini" ? geminiLayout(req) : f === "flux" ? fluxLayout(req) : gptLayout(req); },
    textLayout(req) { const f = familyOf(req); return f === "gemini" ? geminiTextLayout(req) : f === "flux" ? fluxTextLayout(req) : gptTextLayout(req); },
    async edit(req, ctx) { const f = familyOf(req); return f === "gemini" ? geminiEdit(req, ctx) : f === "flux" ? fluxEdit(req, ctx) : gptEdit(req, ctx); },
    async generate(req, ctx) { const f = familyOf(req); if (f === "gpt") return gptGenerate(req, ctx); return this.edit(req, ctx); },
    // exported for the protocol test
    _sizeFor: sizeFor,
    _familyOf: familyOf,
};
