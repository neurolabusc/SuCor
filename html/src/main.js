import { inputs, jobFor, readSeries, outputVolume, archive } from './data.js'
import { initViewer, show } from './viewer.js'

const $ = id => document.getElementById(id)
const descriptions = {
  pair: 'Two opposite 4D DWI series. Correct susceptibility, eddy currents and motion in both.',
  reverse: 'One 4D DWI and a reverse b0. Correct susceptibility, eddy currents and motion in the DWI.',
  single: 'One 4D DWI. Correct eddy currents and motion without a susceptibility field.'
}
const source = $('source')
const exampleNames = [...source.options].map(o => o.text)
const narrow = matchMedia('(max-width: 700px)')
narrow.onchange = () => {
  const short = ['Single DWI', 'DWI + b0', 'DWI + DWI']
  short.forEach((text, i) => { source.options[i].text = narrow.matches ? text : exampleNames[i] })
}
narrow.onchange()
const manager = $('manager')
let previous = source.value
let scans = [], selectedIndex = 0, result, worker, loading = false, corrected = false, timeout

function status(text, error = false) {
  clearTimeout(timeout)
  $('status').hidden = !text
  $('status').textContent = text
  $('status').classList.toggle('error', error)
  if (error) timeout = setTimeout(() => status(''), 7000)
}

function message(text, error = false) {
  $('message').textContent = text
  $('message').classList.toggle('error', error)
}

function mode(list) {
  return list.length < 2 ? 'single' : list[1].grad ? 'pair' : 'reverse'
}

function reason(list) {
  try { jobFor(list); return '' } catch (e) { return e.message }
}

function refresh() {
  const problem = reason(scans)
  const busy = loading || !!worker
  source.disabled = busy
  $('series').disabled = loading
  if ($('manage')) $('manage').disabled = busy
  $('run').disabled = loading || !!problem
  $('run').title = problem || (worker ? 'Cancel correction' : descriptions[mode(scans)])
  $('run').setAttribute('aria-label', worker ? 'Cancel correction' : 'Run SuCor')
  $('run').querySelector('span').textContent = worker ? 'Cancel' : 'Run SuCor'
  $('run').classList.toggle('busy', !!worker)
  $('download').disabled = busy || !result
}

function install(list, sample = false) {
  scans = list
  result = null
  for (const s of scans) delete s.corrected
  status('')
  $('series').replaceChildren(...scans.map((s, i) => new Option(s.label, i)))
  if (!scans.length) $('series').add(new Option('No scan', ''))
  const manage = new Option('Manage inputs…', 'manage')
  manage.id = 'manage'
  $('series').add(manage)
  source.querySelector('[value=local]').textContent = !scans.length ? 'Choose scans…' :
    { single: 'My DWI', reverse: 'My DWI + reverse b0', pair: 'My paired DWI' }[mode(scans)]
  previous = source.value = sample ? mode(scans) : 'local'
  refresh()
  return display(false, true)
}

let draft, slots, editing, controller

function validateDraft() {
  const error = reason(draft)
  const incomplete = !editing && slots === 2 && draft.length === 1
  const clear = editing && !draft.length
  $('done').disabled = !clear && (!!error || incomplete)
  $('done').textContent = clear ? 'Clear scans' : draft.length === 1 && !incomplete ? 'Use single DWI' : 'Use scans'
  $('clear').disabled = !draft.length
  if (clear) return message('Clear the current inputs and results.')
  if (!draft.length) return message('Files stay in this browser.')
  if (incomplete) return message('Add the opposite scan to complete the pair.')
  message(error || descriptions[mode(draft)], !!error)
}

function edit(list) {
  draft = list
  $('items').replaceChildren()
  for (const s of draft) {
    const item = $('item').content.cloneNode(true)
    item.querySelector('strong').textContent = s.label
    item.querySelector('small').textContent = s.grad ? `${s.raw.nt} volumes · ${s.dim.join(' × ')}` : '3D reference · assumed b0'
    const pe = item.querySelector('.pe')
    pe.value = s.pe
    if (s.axis) pe.options[0].textContent = s.axis + '±'
    pe.onchange = () => { s.pe = pe.value; validateDraft() }
    const remove = item.querySelector('.remove')
    remove.setAttribute('aria-label', 'Remove ' + s.label)
    remove.onclick = () => edit(draft.filter(v => v !== s))
    $('items').append(item)
  }
  validateDraft()
}

function manage(count, existing = false) {
  controller?.abort()
  controller = null
  $('open').disabled = $('folder').disabled = false
  editing = existing
  slots = count
  $('description').textContent = slots === 1 ? 'Choose a single 4D DWI series.' :
    'Add scans together or separately. Pair a 4D DWI with an opposite DWI or one reverse b0 image.'
  edit(existing ? scans.map(s => ({ ...s })) : [])
  manager.showModal()
}

function display(after = false, fresh = false) {
  selectedIndex = $('series').selectedIndex
  const scan = scans[selectedIndex]
  corrected = after && !!scan?.corrected
  $('series').title = scan ? scan.label + ' · ' + (scan.pe || scan.axis || 'Unknown PE') : 'No images'
  $('corrected').disabled = $('compare').disabled = !scan?.corrected
  $('original').disabled = !scan
  $('original').setAttribute('aria-pressed', !corrected)
  $('corrected').setAttribute('aria-pressed', corrected)
  $('compare').setAttribute('aria-pressed', corrected)
  $('compare').title = corrected ? 'Show original' : 'Show corrected'
  $('compare').setAttribute('aria-label', $('compare').title)
  return show(scan, corrected, fresh).catch(e => status(e.message, true))
}

async function sampleScan(side, firstB0 = false) {
  const files = await Promise.all(['nii.gz', 'json', 'bval', 'bvec'].map(async ext => {
    const name = `DWI_dir80_${side}.${ext}`
    const response = await fetch('./samples/' + name)
    if (!response.ok) throw Error('Could not load ' + name)
    return new File([await response.blob()], name)
  }))
  const [entry] = await inputs(files)
  return readSeries({ ...entry, firstB0 })
}

async function loadDemo() {
  loading = true
  refresh()
  status('Loading demo scans…')
  try {
    const scans = [sampleScan('AP')]
    if (source.value !== 'single') scans.push(sampleScan('PA', source.value === 'reverse'))
    await install(await Promise.all(scans), true)
  } catch (e) {
    source.value = previous
    if (!scans.length) await install([])
    status(e.message, true)
  } finally {
    loading = false
    refresh()
  }
}

function choose(entries, slots) {
  if (entries.length <= slots) return entries
  const dlg = $('chooser')
  const first = $('first'), second = $('second')
  for (const el of [first, second]) {
    el.replaceChildren()
    entries.forEach((e, i) => el.add(new Option((e.label ?? e.stem) + (e.bval ? ' · gradients' : ''), i)))
  }
  $('other').hidden = second.hidden = slots === 1
  second.add(new Option('None', ''), 0)
  second.value = ''
  dlg.returnValue = ''
  dlg.showModal()
  return new Promise(resolve => {
    dlg.addEventListener('close', () => resolve(dlg.returnValue !== 'use' ? [] :
      [entries[first.value], ...(second.value && second.value !== first.value ? [entries[second.value]] : [])]), { once: true })
  })
}

async function addFiles(files) {
  if (!files.length) return
  const request = new AbortController()
  controller = request
  for (const el of manager.querySelectorAll('button:not(#cancel), select')) el.disabled = true
  message('Reading scans…')
  let error
  try {
    const entries = await inputs(files, request.signal)
    request.signal.throwIfAborted()
    const selected = await choose(entries, slots)
    if (!selected.length) return
    const added = await Promise.all(selected.map(readSeries))
    request.signal.throwIfAborted()
    const list = draft.length + added.length <= slots ? [...draft, ...added] : added
    if (!list[0].grad) list.reverse()
    edit(list)
  } catch (e) {
    if (!request.signal.aborted) error = e.message
  } finally {
    if (controller === request) {
      controller = null
      for (const el of manager.querySelectorAll('button, select')) el.disabled = false
      validateDraft()
      if (error) message(error, true)
    }
  }
}

function finish() {
  worker?.terminate()
  worker = null
  refresh()
  status('')
}

$('run').onclick = () => {
  if (worker) return finish()
  const started = performance.now()
  try {
    const job = jobFor(scans)
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
    refresh()
    status('Starting SuCor…')
    worker.onerror = e => { finish(); status(e.message || 'Could not start SuCor.', true) }
    worker.onmessage = ({ data }) => {
      if (data.progress) return status('SuCor · ' + data.progress + '…')
      finish()
      if (data.error) return status(data.error, true)
      try {
        const corrected = scans.map((s, i) => {
          const pixels = i ? data.result.minus : data.result.plus
          return pixels ? outputVolume(scans[0], s, pixels, s.stem + '_corrected') : null
        })
        scans.forEach((s, i) => { s.corrected = corrected[i] })
        result = data.result
        refresh()
      } catch (e) { return status(e.message, true) }
      if (!scans[+$('series').value].corrected) $('series').value = '0'
      display(true)
      status(`Corrected in ${((performance.now() - started) / 1000).toFixed(1)} s`)
      timeout = setTimeout(() => status(''), 2600)
    }
    worker.postMessage({ job })
  } catch (e) { finish(); status(e.message, true) }
}

$('download').onclick = async () => {
  loading = true
  refresh()
  status('Preparing ZIP…')
  try {
    const link = document.createElement('a')
    link.href = URL.createObjectURL(await archive(scans, result))
    link.download = `sucor-${mode(scans)}.zip`
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 30000)
    status('')
  } catch (e) { status(e.message, true) }
  finally { loading = false; refresh() }
}

$('original').onclick = () => display()
$('corrected').onclick = () => display(true)
$('compare').onclick = () => display(!corrected)
$('series').onchange = () => {
  if ($('series').value !== 'manage') return display(corrected)
  $('series').selectedIndex = selectedIndex
  manage(2, true)
}
source.onchange = () => {
  if (!source.value.startsWith('choose')) return loadDemo()
  const count = source.value === 'choose-single' ? 1 : 2
  source.value = previous
  manage(count)
}
$('cancel').onclick = () => manager.close()
manager.onclose = () => {
  if (manager.open) return
  controller?.abort()
  controller = null
  draft = []
  $('items').replaceChildren()
}
$('done').onclick = () => {
  if (draft.length !== scans.length || draft.some((s, i) => s.volume !== scans[i].volume || s.pe !== scans[i].pe))
    install(draft)
  manager.close()
}
$('clear').onclick = () => edit([])
$('aboutBtn').onclick = () => $('about').showModal()
$('guide').onclick = () => $('help').showModal()
$('options').onclick = e => { if (e.target.closest('button')) $('options').hidePopover() }
$('open').onclick = () => $('files').click()
$('folder').onclick = () => $('directory').click()
for (const id of ['files', 'directory']) $(id).onchange = e => {
  addFiles([...e.target.files])
  e.target.value = ''
}
try {
  await initViewer()
  await loadDemo()
} catch (e) {
  $('empty').textContent = 'NiiVue could not start. Check that WebGL 2 is enabled. ' + e.message
}
