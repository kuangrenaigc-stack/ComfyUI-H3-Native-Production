import { app } from "../../scripts/app.js";

const clearLabel = "清除提示詞";

app.registerExtension({
    name: "H3.UnifiedCreationV2.ClearPrompt",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "H3UnifiedCreationV2") return;

        const previous = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = previous?.apply(this, args);
            if (this.widgets?.some(widget => widget.name === clearLabel)) return result;

            const button = this.addWidget("button", clearLabel, null, () => {
                const script = this.widgets?.find(widget => widget.name === "script");
                if (!script?.value) return;

                const graph = this.graph;
                graph?.beforeChange?.(this);
                script.value = "";
                graph?.afterChange?.(this);
                this.setDirtyCanvas(true, true);
            }, { serialize: false });
            button.serialize = false;
            return result;
        };
    },
});
