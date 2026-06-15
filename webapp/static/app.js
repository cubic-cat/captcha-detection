// 验证码识别可视化前端脚本
// 自动识别类型，不需要用户手动选择

const state = {
    images: [],         // [{id, name}]
    currentIndex: 0,
    lastResult: null,
    lastType: null,
    detectedClasses: [], // 存储当前九宫格图片实际预测出的分类
};

const $ = (id) => document.getElementById(id);

// ---------------------------- 初始化 ----------------------------
window.addEventListener("DOMContentLoaded", () => {
    $("folderInput").addEventListener("change", handleUpload);
    $("filesInput").addEventListener("change", handleUpload);
    $("prevBtn").addEventListener("click", () => goTo(state.currentIndex - 1));
    $("nextBtn").addEventListener("click", () => goTo(state.currentIndex + 1));
    $("recognizeBtn").addEventListener("click", () => runRecognize(false));
    $("reRecognizeBtn").addEventListener("click", () => runRecognize(true));

    // 页面加载时自动获取 images/ 目录下已有图片
    loadImages();
});

// ---------------------------- 自动加载图片列表 ----------------------------
async function loadImages() {
    try {
        const resp = await fetch("/api/images");
        const data = await resp.json();
        if (!data.success) throw new Error(data.message || "加载图片列表失败");

        state.images = data.images;
        if (state.currentIndex >= state.images.length) {
            state.currentIndex = 0;
        }
        $("uploadStatus").textContent =
            state.images.length > 0
                ? `已加载 ${state.images.length} 张图片`
                : "images 目录下暂无图片";
        renderCurrent();
    } catch (e) {
        $("uploadStatus").textContent = "加载图片列表失败：" + e.message;
    }
}

// ---------------------------- 上传 ----------------------------
async function handleUpload(ev) {
    const files = Array.from(ev.target.files || []);
    if (!files.length) return;

    const fd = new FormData();
    files.forEach((f) => fd.append("files", f, f.name));

    $("uploadStatus").textContent = `上传中... (${files.length} 张)`;
    try {
        const resp = await fetch("/api/upload", { method: "POST", body: fd });
        const data = await resp.json();
        if (!data.success) throw new Error(data.message || "上传失败");
        // 上传成功后重新加载 images/ 目录列表
        await loadImages();
        $("uploadStatus").textContent = `已上传 ${data.count} 张图片`;
        // 自动定位到新上传的第一张图片
        const uploadedNames = files.map((f) => f.name).sort();
        if (uploadedNames.length > 0) {
            const idx = state.images.findIndex((img) => img.name === uploadedNames[0]);
            if (idx >= 0) {
                state.currentIndex = idx;
                renderCurrent();
            }
        }
    } catch (e) {
        $("uploadStatus").textContent = "上传失败：" + e.message;
    } finally {
        ev.target.value = "";
    }
}

// ---------------------------- 翻页 ----------------------------
function goTo(idx) {
    if (!state.images.length) return;
    if (idx < 0) idx = 0;
    if (idx >= state.images.length) idx = state.images.length - 1;
    if (idx === state.currentIndex) return;
    state.currentIndex = idx;
    state.lastResult = null;
    state.lastType = null;
    $("nineGridControls").classList.add("hidden");
    renderCurrent();
}

function renderCurrent() {
    const total = state.images.length;
    $("pageInfo").textContent = total
        ? `${state.currentIndex + 1} / ${total}`
        : "0 / 0";

    if (!total) {
        $("originalImg").removeAttribute("src");
        clearOverlay();
        $("resultArea").textContent = "暂无结果";
        return;
    }

    const cur = state.images[state.currentIndex];
    const url = `/api/image/${encodeURIComponent(cur.id)}`;
    const img = $("originalImg");
    img.onload = () => {
        drawOverlay(); // 还没识别时叠加图就显示原图
    };
    img.src = url;
    $("resultArea").textContent = "暂无结果";
}

// ---------------------------- 识别 ----------------------------
async function runRecognize(isReRecognize = false) {
    if (!state.images.length) {
        alert("请先上传图片");
        return;
    }
    const cur = state.images[state.currentIndex];

    // 如果只是重新选择下拉框中的目标，直接用刚才缓存的识别结果重新绘制
    // 以及渲染对应结果即可，完全没有必要往后端发任何请求！
    if (isReRecognize && state.lastType === "nine_grid" && state.lastResult) {
        const selectedClass = $("targetClass").value;
        
        // 计算置信度 > 90% 的格子
        const highlight = [];
        const cells = state.lastResult.cell_predictions || [];
        cells.forEach((cell) => {
            const probs = cell.probs || {};
            let tgt_prob = 0.0;
            for (let k in probs) {
                if (k.toLowerCase() === selectedClass.toLowerCase()) {
                    tgt_prob = probs[k];
                    break;
                }
            }
            if (tgt_prob >= 0.9) {
                highlight.push({ cell_id: cell.cell_id, prob: tgt_prob });
            }
        });
        
        state.lastResult.highlight_cells = highlight;
        renderResult("nine_grid", state.lastResult);
        drawOverlay();
        return;
    }

    const body = { image_id: cur.id };

    $("resultArea").textContent = "识别中...";
    try {
        const resp = await fetch("/api/recognize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        const data = await resp.json();
        if (!data.success) throw new Error(data.message || "识别失败");

        state.lastResult = data.result;
        state.lastType = data.type;
        state.lastBbox = data.bbox || null;
        state.lastSource = data.type_source || "";

        // 如果识别为九宫格：
        if (data.type === "nine_grid") {
            $("nineGridControls").classList.remove("hidden");
            
            // 如果是全新识别（第一次进），后端会返回 detected_classes (这张图预测出的实际分类)
            // 我们用它来动态刷新下拉框
            if (!isReRecognize && data.detected_classes) {
                state.detectedClasses = data.detected_classes;
                const sel = $("targetClass");
                const oldVal = sel.value;
                sel.innerHTML = "";
                
                if (state.detectedClasses.length === 0) {
                    const opt = document.createElement("option");
                    opt.textContent = "未检测到任何类别";
                    sel.appendChild(opt);
                } else {
                    state.detectedClasses.forEach((cls) => {
                        const opt = document.createElement("option");
                        opt.value = cls;
                        opt.textContent = cls;
                        sel.appendChild(opt);
                    });
                }
                // 默认选中第一个
                if (sel.options.length > 0) {
                    sel.selectedIndex = 0;
                }
            }
        } else {
            $("nineGridControls").classList.add("hidden");
        }

        renderResult(data.type, data.result);
        drawOverlay();
    } catch (e) {
        $("resultArea").textContent = "识别失败：" + e.message;
    }
}

// ---------------------------- 结果展示 ----------------------------
function renderResult(type, result) {
    const area = $("resultArea");
    area.innerHTML = "";

    // 顶部分类标签
    const tag = document.createElement("div");
    tag.className = "type-tag";
    const srcLabel =
        state.lastSource === "multimodal"
            ? "（多模态AI）"
            : state.lastSource === "fallback"
            ? "（规则兜底）"
            : "";
    tag.textContent = "分类：" + typeLabel(type) + srcLabel;
    area.appendChild(tag);

    const addLine = (label, value) => {
        const div = document.createElement("div");
        div.className = "kv";
        const l = document.createElement("span");
        l.className = "label";
        l.textContent = label + "：";
        const v = document.createElement("span");
        v.className = "value";
        v.textContent = value;
        div.appendChild(l);
        div.appendChild(v);
        area.appendChild(div);
    };

    if (type === "ocr") {
        addLine("识别文字", result.text || "N/A");
    } else if (type === "math") {
        addLine("计算结果", result.answer || "N/A");
    } else if (type === "nine_grid") {
        const tgt = $("targetClass").value;
        addLine("目标类别", tgt || "(未选择)");
        const highlight = result.highlight_cells || [];
        const cellIds = highlight.map((c) => c.cell_id).sort((a, b) => a - b);
        addLine(
            "选中格子(>90%)",
            cellIds.length ? cellIds.join("、") : "无符合格子"
        );
    } else if (type === "slider") {
        const ans = result.answer;
        if (ans && ans.box) {
            const b = ans.box;
            addLine(
                "缺口框坐标",
                `[x1=${b.x1}, y1=${b.y1}, x2=${b.x2}, y2=${b.y2}]`
            );
        } else {
            addLine("缺口框坐标", "未检测到");
        }
    }
}

function typeLabel(t) {
    return (
        { ocr: "OCR 文字", math: "算术", nine_grid: "九宫格", slider: "滑块" }[t] || t
    );
}

// ---------------------------- 叠加图绘制 ----------------------------
function clearOverlay() {
    const canvas = $("overlayCanvas");
    const ctx = canvas.getContext("2d");
    canvas.width = 0;
    canvas.height = 0;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function drawOverlay() {
    const canvas = $("overlayCanvas");
    const ctx = canvas.getContext("2d");
    const img = $("originalImg");
    if (!img.src || !img.complete || !img.naturalWidth) return;

    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0);

    if (!state.lastResult) return;

    // 绘制多模态识别的边界框（只画框线，不填充）
    if (state.lastBbox && state.lastBbox.length === 4) {
        const [x1, y1, x2, y2] = state.lastBbox;
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(255, 165, 0, 0.9)";  // 橙色
        ctx.setLineDash([8, 4]);  // 虚线样式
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.setLineDash([]);  // 重置为实线
    }

    const r = state.lastResult;
    const type = state.lastType;

    if (type === "math") {
        const dets = r.detections || [];
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#ef4444";
        ctx.fillStyle = "#ef4444";
        ctx.font = "16px sans-serif";
        dets.forEach((d) => {
            const b = d.box;
            ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
            ctx.fillText(d.token, b.x1, Math.max(b.y1 - 4, 12));
        });
    } else if (type === "slider") {
        const ans = r.answer;
        if (ans && ans.box) {
            const b = ans.box;
            ctx.lineWidth = 3;
            ctx.strokeStyle = "#2563eb";
            ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
            ctx.fillStyle = "#2563eb";
            ctx.beginPath();
            ctx.arc(ans.target_x, ans.target_y, 4, 0, Math.PI * 2);
            ctx.fill();
        }
    } else if (type === "nine_grid") {
        const highlight = r.highlight_cells || [];
        const ids = new Set(highlight.map((c) => c.cell_id));

        const W = canvas.width;
        const H = canvas.height;
        const gb = r.grid_bbox;
        const x1 = gb ? gb[0] : 0;
        const y1 = gb ? gb[1] : 0;
        const x2 = gb ? gb[2] : W;
        const y2 = gb ? gb[3] : H;
        const cw = (x2 - x1) / 3;
        const ch = (y2 - y1) / 3;

        ctx.lineWidth = 4;
        ctx.font = "bold 28px sans-serif";

        for (let i = 0; i < 9; i++) {
            const cellId = i + 1;
            const row = Math.floor(i / 3);
            const col = i % 3;
            const cx1 = x1 + col * cw;
            const cy1 = y1 + row * ch;
            if (ids.has(cellId)) {
                ctx.strokeStyle = "rgba(34,197,94,0.95)";
                ctx.fillStyle = "rgba(34,197,94,0.28)";
                ctx.fillRect(cx1, cy1, cw, ch);
                ctx.strokeRect(cx1, cy1, cw, ch);
                ctx.fillStyle = "#15803d";
                ctx.fillText(String(cellId), cx1 + 10, cy1 + 32);
            }
        }
    }
}
