import { NiiVue, getVoxelValue, robustMinMax } from '@niivue/niivue/webgl2'

const $ = id => document.getElementById(id)
const crosshairWidth = 4
const nv = new NiiVue({
  backgroundColor: [35 / 255, 39 / 255, 46 / 255, 1],
  crosshairColor: [0.36, 0.88, 0.81, 0.8], crosshairGap: 5, crosshairWidth,
  isDragDropEnabled: false, isFrameHotKeyEnabled: true, sliceAlignment: $('space').querySelector(':checked').value,
  showRender: 1, tileMargin: 8, fontColor: [0.82, 0.88, 0.92, 1], isOrientCubeVisible: false, isColorbarVisible: false
})
let current, timer, frame = 0, voxel, task = Promise.resolve()
const trace = $('trace')
const seek = $('seek')

function stop() {
  clearInterval(timer)
  timer = null
  $('play').classList.remove('playing')
  $('play').title = 'Play'
  $('play').setAttribute('aria-label', 'Play')
}

function draw() {
  const width = trace.clientWidth, height = trace.clientHeight
  trace.width = width * devicePixelRatio
  trace.height = height * devicePixelRatio
  const v = nv.volumes[0]
  if (!v || !voxel || !width || !current) return
  const ctx = trace.getContext('2d')
  ctx.scale(devicePixelRatio, devicePixelRatio)
  const values = Array.from({ length: v.nFrame4D }, (_, t) => getVoxelValue(v, ...voxel, t))
  const lo = Math.min(0, ...values), span = Math.max(1, Math.max(...values) - lo)
  const x = i => 8 + (width - 16) * i / Math.max(1, values.length - 1)
  const y = i => height - 7 - (height - 15) * (values[i] - lo) / span
  ctx.strokeStyle = '#323841'
  for (let i = 0; i <= 3; i++) {
    const pos = 8 + (height - 15) * i / 3
    ctx.beginPath()
    ctx.moveTo(8, pos)
    ctx.lineTo(width - 8, pos)
    ctx.stroke()
  }
  ctx.beginPath()
  values.forEach((_, i) => ctx.lineTo(x(i), y(i)))
  ctx.strokeStyle = '#5be0cf'
  ctx.lineWidth = 1.7
  ctx.stroke()
  ctx.lineTo(width - 8, height - 7)
  ctx.lineTo(8, height - 7)
  const shade = ctx.createLinearGradient(0, 0, 0, height)
  shade.addColorStop(0, '#5be0cf45')
  shade.addColorStop(1, '#5be0cf05')
  ctx.fillStyle = shade
  ctx.fill()
  const at = v.frame4D
  ctx.fillStyle = '#d5fff9'
  ctx.fillRect(x(at) - 0.75, 0, 1.5, height)
  ctx.beginPath()
  ctx.arc(x(at), y(at), 4, 0, Math.PI * 2)
  ctx.fill()
  $('voxel').textContent = `Voxel  ${voxel.join(', ')}   ·   ${values[at].toFixed(1)}`
}

function update() {
  const n = current?.raw.nt ?? 0
  for (const id of ['prev', 'next', 'play', 'seek']) $(id).disabled = n < 2
  const at = nv.volumes[0]?.frame4D ?? 0
  seek.max = Math.max(1, n)
  seek.value = at + 1
  $('number').textContent = n ? at + 1 : '–'
  $('total').textContent = n ? '/ ' + n : ''
  $('weight').textContent = n ? `b = ${current.grad?.bvals[at] ?? 0} s/mm²` : ''
  draw()
}

// Keep the same intensity window for an original frame and its correction.
function windowFrame(scan, v, at) {
  const { img, nVox3D, hdr } = scan.volume
  const range = robustMinMax(img.subarray(at * nVox3D, (at + 1) * nVox3D))
  if (!range) return
  const [low, high] = range.slice(0, 2).map(x => x * hdr.scl_slope + hdr.scl_inter)
  v.calMin = Math.min(low, high)
  v.calMax = Math.max(low, high)
}

function move(step) {
  const v = nv.volumes[0]
  if (v) nv.setFrame4D(v.id, (v.frame4D + v.nFrame4D + step) % v.nFrame4D)
}

export async function initViewer() {
  await nv.attachToCanvas($('scan'))
  nv.addEventListener('locationChange', ({ detail }) => {
    voxel = detail.values[0]?.vox.map(Math.round)
    draw()
  })
  nv.addEventListener('frameChange', ({ detail }) => {
    if (current?.raw.nt > 1) {
      frame = detail.frame
      const v = nv.volumes[0]
      windowFrame(current, v, frame)
    }
    update()
  })
  new ResizeObserver(draw).observe(trace)
  $('next').onclick = () => move(1)
  $('prev').onclick = () => move(-1)
  $('play').onclick = () => {
    if (timer) return stop()
    $('play').classList.add('playing')
    $('play').title = 'Pause'
    $('play').setAttribute('aria-label', 'Pause')
    timer = setInterval(() => move(1), 250)
  }
  seek.oninput = () => {
    stop()
    nv.setFrame4D(nv.volumes[0].id, +seek.value - 1)
  }
  $('view').onchange = () => {
    nv.sliceType = +$('view').value
    $('options').hidePopover()
  }
  $('space').onchange = e => { nv.sliceAlignment = e.target.value }
  $('crosshair').onclick = () => {
    nv.crosshairWidth = nv.crosshairWidth ? 0 : crosshairWidth
    $('crosshair').setAttribute('aria-pressed', !!nv.crosshairWidth)
  }
  $('reset').onclick = reset
  const compact = matchMedia('(max-width: 980px)')
  compact.onchange = () => {
    if (compact.matches) $('mobileView').append($('view'))
    else $('more').before($('view'))
  }
  compact.onchange()
  update()
}

function reset() {
  nv.crosshairPos = [0.5, 0.5, 0.5]
  nv.pan2Dxyzmm = [0, 0, 0, 1]
  nv.scaleMultiplier = 1
  nv.renderPan = [0, 0]
  nv.azimuth = 125
  nv.elevation = 15
}

export function show(scan, corrected, fresh = false) {
  stop()
  task = task.catch(() => {}).then(async () => {
    current = scan
    if (fresh) frame = 0
    $('empty').hidden = !!scan
    $('empty').textContent = 'Add NIfTI or DICOM files to view a scan.'
    $('filename').textContent = scan ? scan.label + (corrected ? ' · Corrected' : ' · Original') : ''
    $('dims').textContent = scan ? scan.dim.join(' × ') : ''
    $('voxel').textContent = ''
    if (scan) {
      const v = corrected ? scan.corrected : scan.volume
      v.frame4D = Math.min(frame, v.nFrame4D - 1)
      windowFrame(scan, v, v.frame4D)
      const pos = [...nv.crosshairPos]
      await nv.loadVolumes([v])
      if (fresh) reset()
      else nv.crosshairPos = pos
      voxel = nv.mm2vox(nv.getCrosshairPos()).map(Math.round)
    } else if (nv.volumes.length) await nv.removeVolume(0)
    update()
  })
  return task
}
