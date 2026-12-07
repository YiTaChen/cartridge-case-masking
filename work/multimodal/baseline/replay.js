"use strict";

const progress = document.getElementById("result");
const rank = Number(location.pathname.split("/").at(-1));
const keys = ["red","green","cyan","drag"];
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");

async function loadGray(id) {
  const response = await fetch("/source/" + encodeURIComponent(id));
  if (!response.ok) throw new Error("Missing gray copy for " + id);
  const url = URL.createObjectURL(await response.blob());
  try {
    const original = new Image();
    original.src = url;
    await original.decode();
    return original;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function encode({size,mask,status}) {
  canvas.width = canvas.height = size;
  const pixels = context.createImageData(size,size);
  let count = 0;
  for (let index = 0; index < mask.length; index++) {
    const j = 4 * index;
    const value = 255 * mask[index];
    pixels.data[j] = pixels.data[j+1] = pixels.data[j+2] = value;
    pixels.data[j+3] = 255;
    count += mask[index];
  }
  context.putImageData(pixels,0,0);
  return {size,status,count,png:canvas.toDataURL("image/png").split(",")[1]};
}

async function predictView(image, assignmentGreen) {
  const packet = await window.segmentImage(image);
  const lookup = name => window.PILOT_DATA.model.thresholds[name] ?? .5;
  const legacy = window.physicalReview.legacyLayers(packet, lookup);
  const intermediate = await window.grayUplift.predict(image,{cyan:legacy.cyan,drag:legacy.drag});
  const result = await window.physicalReview.run(image,{legacy,quality:packet.quality},intermediate,{assignmentGreen});
  if (assignmentGreen && !result.layers.red.mask.some(Boolean)) {
    const recovered = window.assignmentRedCrop.fromImage(image, packet, result.layers.cyan);
    if (recovered) {
      result.layers.red = recovered;
      result.notes = [...result.notes.filter(note => note !== "端面邊界待複核。"),
        "沿上傳影像保留有模型與亮度支持的端面候選。"];
    }
  }
  return result;
}

async function predict(id, mode) {
  const source = await loadGray(id);
  if (!window.physicalReview.isGrayscale(source)) throw new Error("Copies must be grayscale");
  const assignmentGreen = mode === "assignment_gray";
  const alignAllLayers = assignmentGreen || mode === "height_palette";
  const alignment = mode ? window.grayOrientation.align(source) : null;
  const result = await predictView(alignAllLayers && alignment ? alignment.image : source, assignmentGreen);
  if (alignment && !alignAllLayers) {
    const aligned = await predictView(alignment.image, false);
    result.layers.drag = alignment.restore(aligned.layers.drag);
  } else if (mode && !alignment) {
    const {size} = result.layers.drag;
    result.layers.drag = {size, mask: new Uint8Array(size * size), status: "review"};
    result.notes.push("原圖的拖痕方向證據不足，列為待複核。");
  }
  return {
    id,width:source.naturalWidth,height:source.naturalHeight,
    layers:Object.fromEntries(keys.map(key => [key,
      encode(alignment && alignAllLayers ? alignment.restore(result.layers[key]) : result.layers[key])])),
    notes:result.notes,
    ...(mode && {orientation: alignment ? {rotationRadians: alignment.angle} : null}),
  };
}

async function post(action, body) {
  const response = await fetch("/"+action+"/"+rank, {method:"POST",body:JSON.stringify(body)});
  if (!response.ok) throw new Error(action+" "+response.status+" "+await response.text());
}

async function run() {
  const response=await fetch("/ids/"+rank);
  const queue=await response.json();
  for (let index=0;index<queue.length;index++) {
    const {id, mode}=queue[index];
    try {
      await post("case",await predict(id,mode));
    } catch(error) {
      await post("case",{id,error:String(error)});
    }
    progress.textContent="WORKING "+(index+1)+"/"+queue.length;
  }
  await post("done",{userAgent:navigator.userAgent});
  progress.textContent="PASS "+rank+" "+queue.length;
}
run().catch(error=>{progress.textContent="FAIL "+error.message;console.error(error);});
