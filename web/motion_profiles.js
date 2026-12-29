import { app } from "../../scripts/app.js";

// Apply presets to the graph values themselves. Saved graphs and API requests
// remain self-contained, even when another client lacks this menu extension.
const firstType = "H3NaturalFirstPass";
const profileKey = "h3MotionPreset";
const balanced = { steps: 8, turbo: true, attention: "preview4", face: false };
const quality = { steps: 20, turbo: false, attention: "dense", face: true };

function target(source, type, input, role) {
    const graph = source.graph;
    const matching = graph.findNodesByType(type).filter(node => {
        if (node.properties?.[profileKey] !== role) return false;
        const index = node.inputs.findIndex(port => port.name === input);
        return index >= 0 && node.getInputNode(index) === source;
    });
    return matching.length === 1 ? matching[0] : null;
}

function selection(first) {
    if (!first?.graph || first.type !== firstType || first.properties?.[profileKey] !== "first") return null;
    const face = target(first, "H3NaturalFace", "take", "face");
    const wide = target(first, "H3NaturalWide", "take", "wide");
    if (!face || !wide) return null;
    const intermediate = target(wide, "SaveVideo", "video", "intermediate");
    const fields = [
        [first, "turbo", "turbo"],
        [first, "steps", "steps"],
        [first, "attention", "attention"],
        [face, "enable", "face"]
    ];
    const edits = [];
    for (const [node, name, key] of fields) {
        const widget = node.widgets?.find(w => w.name === name);
        const port = node.inputs?.find(p => p.name === name);
        if (!widget || widget.disabled || port?.link != null) return null;
        edits.push({ widget, key });
    }
    return { edits, intermediate };
}

function applyPreset(first, profile) {
    const current = selection(first);
    if (!current) return;
    const { edits, intermediate } = current;
    const graph = first.graph;
    graph.beforeChange?.();
    try {
        for (const { widget, key } of edits) {
            widget.value = profile[key];
        }
        // Without a face pass the final output already contains the wide pass.
        if (intermediate) intermediate.mode = profile.face ? 0 : 2;
    } finally {
        graph.afterChange?.();
        graph.setDirtyCanvas?.(true, true);
    }
}

app.registerExtension({
    name: "H3Metal.MotionProfiles",
    getNodeMenuItems(node) {
        if (!selection(node)) return [];
        const locale = app.ui?.settings?.getSettingValue?.("Comfy.Locale") || navigator.language;
        const zh = /^zh/i.test(locale);
        return [
            { content: zh ? "H3 · 均衡（8 步 Turbo）" : "H3 · Balanced (8-step Turbo)",
              callback: () => applyPreset(node, balanced) },
            { content: zh ? "H3 · 高质量（20 步）" : "H3 · High quality (20 steps)",
              callback: () => applyPreset(node, quality) }
        ];
    }
});
