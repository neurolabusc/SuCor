import { convert, groupOutputs } from '@niivue/dcm2niix'
import { getTypedArrayConstructor, nii2volume, swapBytesInPlace, writeVolume } from '@niivue/niivue/webgl2'
import { isCompressed, decompressAsync, isNIFTI1, readHeader } from 'nifti-reader-js'
import { strToU8, zipSync } from 'fflate'

export async function inputs(files, signal) {
  if (files.reduce((n, f) => n + f.size, 0) >= 2 ** 31) throw Error('Select less than 2 GiB of files at a time.')
  if (files.some(f => /\.nii(\.gz)?$/i.test(f.name))) {
    // groupOutputs uses relativePath to distinguish scans with the same name in different folders.
    for (const f of files) if (f.webkitRelativePath) f.relativePath = f.webkitRelativePath
    const series = await groupOutputs(files)
    for (const s of series) s.label = (s.image.relativePath ?? s.image.name).replace(/\.nii(\.gz)?$/i, '')
    return series
  }
  if (files.every(f => /\.(json|bval|bvec)$/i.test(f.name))) throw Error('Include the NIfTI image with its gradient files.')
  const { series, exitCode } = await convert(files, { signal, args: ['-f', '%s_%p'] })
  if (!series.length || exitCode) throw Error(`DICOM conversion incomplete (code ${exitCode}). Select a complete scan.`)
  const scans = series.filter(s => !s.json?.ImageType?.includes('ADC') && !/_ADC$/i.test(s.stem))
  if (!scans.length) throw Error('Select the source diffusion images instead of derived ADC maps.')
  return scans
}

const numbers = line => line.trim().split(/\s+/).map(Number)

async function gradients({ stem, bval, bvec }, nt) {
  if (!bval || !bvec) throw Error(`Include ${stem}.bval and ${stem}.bvec with the DWI.`)
  const bvals = numbers(await bval.text())
  let table = (await bvec.text()).trim().split(/\r?\n/).map(numbers)
  if (bvals.length !== nt || bvals.some(b => !Number.isFinite(b) || b < 0))
    throw Error(`${stem} needs ${nt} nonnegative b-values.`)
  if (table.length === nt && nt !== 3 && table.every(row => row.length === 3))
    table = [0, 1, 2].map(axis => table.map(row => row[axis]))
  if (table.length !== 3 || table.some(row => row.length !== nt || !row.every(Number.isFinite)))
    throw Error(`${stem} needs ${nt} gradient directions.`)
  return { bvals, bvecs: table.flat() }
}

export async function readSeries(entry) {
  const { image, stem, label = stem, json } = entry
  if (entry.sidecar && (!json || typeof json !== 'object' || Array.isArray(json))) throw Error(`Invalid ${stem}.json`)
  let buf = await image.arrayBuffer()
  if (isCompressed(buf)) buf = await decompressAsync(buf)
  if (!isNIFTI1(buf)) throw Error(`${stem} must be a single-file NIfTI-1 image.`)
  const hdr = readHeader(buf)
  const { dims, datatypeCode, vox_offset: offset } = hdr
  const Type = getTypedArrayConstructor(datatypeCode)
  const dim = dims.slice(1, 4)
  const nt = dims[0] === 3 ? 1 : dims[4]
  if (!Type || ![3, 4].includes(dims[0]) || nt < 1 || dim.some(n => n < 2) || dims.slice(5).some(n => n > 1))
    throw Error(`${stem} must be a real-valued 3D or 4D image.`)
  if (![0, 2].includes(hdr.xyzt_units & 7)) throw Error('Use millimetres for spatial units.')
  const width = Type.BYTES_PER_ELEMENT
  const count = nt * dim[0] * dim[1] * dim[2]
  if (offset < 352 || offset % width || hdr.numBitsPerVoxel !== 8 * width || offset + count * width > buf.byteLength)
    throw Error(`Invalid or truncated image: ${stem}`)
  if (!hdr.littleEndian && width > 1) swapBytesInPlace(new Uint8Array(buf, offset, width * count), width)
  if (!hdr.scl_slope) { hdr.scl_slope = 1; hdr.scl_inter = 0 }
  // Match the native CLI's sform preference when the two codes disagree.
  if (hdr.sform_code && hdr.qform_code > hdr.sform_code) {
    const view = new DataView(buf)
    for (let i = 0; i < 12; i++) hdr.affine[i >> 2][i % 4] = view.getFloat32(280 + 4 * i, hdr.littleEndian)
  } else if (!hdr.sform_code && !hdr.qform_code) {
    dim.forEach((n, i) => {
      const step = Math.abs(hdr.pixDims[i + 1]) * (i ? 1 : -1)
      hdr.affine[i][i] = step
      hdr.affine[i][3] = -0.5 * (n - 1) * step
    })
  }
  const affine = hdr.affine.flat()
  if (!affine.every(Number.isFinite)) throw Error(`Invalid image transform for ${stem}.`)
  let grad = nt > 1 ? await gradients(entry, nt) : null
  if (!grad && entry.bval) {
    const value = (await entry.bval.text()).trim()
    if (!value || !(Number(value) >= 0 && Number(value) < 100))
      throw Error('The reverse reference must have one b-value from 0 to below 100.')
  }
  const pe = json?.PhaseEncodingDirection ?? ''
  if (typeof pe !== 'string' || (pe && !/^[ijk]-?$/.test(pe))) throw Error(`Invalid PhaseEncodingDirection for ${stem}.`)
  const readout = json?.TotalReadoutTime
  if (readout != null && !(Number.isFinite(readout) && readout > 0)) throw Error(`Invalid TotalReadoutTime for ${stem}.`)
  const axis = 'ijk'[((hdr.dim_info >> 2) & 3) - 1]
  const raw = { data: new Type(buf, offset, count), nt, slope: hdr.scl_slope, inter: hdr.scl_inter }
  if (entry.firstB0 && grad) {
    const i = grad.bvals.findIndex(b => b < 100)
    if (i < 0) throw Error(`${stem} needs a b0 for the reverse reference.`)
    const n = count / nt
    raw.data = raw.data.slice(i * n, (i + 1) * n)
    dims[0] = 3
    dims[4] = raw.nt = 1
    grad = null
  }
  const volume = nii2volume(hdr, raw.data, stem)
  return { stem, label, dim, affine, raw, volume, grad, pe, axis, readout }
}

function sameGrid(a, b) {
  if (a.dim.some((n, i) => n !== b.dim[i])) return false
  const delta = a.affine.map((v, i) => v - b.affine[i])
  for (let corner = 0; corner < 8; corner++) {
    const xyz = a.dim.map((n, i) => (corner >> i) & 1 ? n - 1 : 0)
    const gap = [0, 4, 8].map(row => xyz.reduce((s, v, i) => s + v * delta[row + i], delta[row + 3]))
    if (Math.hypot(...gap) > 0.1) return false
  }
  return true
}

export function jobFor(scans) {
  const [a, b] = scans
  if (!a?.grad) throw Error('Add a 4D DWI series with gradients.')
  if (b) {
    if (!sameGrid(a, b)) throw Error('The scans must share a spatial grid.')
    if (!a.pe || !b.pe || a.pe[0] !== b.pe[0] || a.pe === b.pe)
      throw Error('Set opposite phase encoding, e.g. j and j-.')
    if (a.readout && b.readout && Math.abs(a.readout / b.readout - 1) > 0.01)
      throw Error('Choose scans with matching readout times.')
    if (scans.some(s => s.grad && !s.grad.bvals.some(v => v < 100)))
      throw Error('Each DWI needs a b0 for field estimation.')
  }
  const axis = a.pe[0] || a.axis
  if (!axis) throw Error('Set the phase-encoding axis on the input.')
  return {
    dim: a.dim, affine: a.affine, peAxis: 'ijk'.indexOf(axis), plus: a.raw,
    minus: b?.raw,
    eddy: { plus: a.grad, minus: b?.grad }
  }
}

export function outputVolume(first, scan, data, name) {
  const hdr = { ...first.volume.hdr, datatypeCode: 16, numBitsPerVoxel: 32,
    vox_offset: 352, scl_slope: 1, scl_inter: 0, cal_min: 0, cal_max: 0,
    sform_code: first.volume.hdr.sform_code || 1, description: 'SuCor' }
  const n = scan?.raw.nt ?? 1
  hdr.dims = [n === 1 ? 3 : 4, ...first.dim, n, 1, 1, 1]
  hdr.pixDims = [...hdr.pixDims]
  hdr.pixDims[4] = scan?.volume.hdr.pixDims[4] ?? 1
  return nii2volume(hdr, data, name)
}

export async function archive(scans, result) {
  const files = {}
  const add = async (name, volume) => {
    const path = name + '.nii.gz'
    files[path] = new Uint8Array(await writeVolume(path, volume.hdr, volume.img.buffer))
  }
  for (const [i, scan] of scans.entries()) {
    if (!scan.corrected) continue
    const name = result.minus ? (i ? 'sucor_minus' : 'sucor_plus') : 'eddy_corrected'
    await add(name, scan.corrected)
    const bvec = i ? result.bvecsMinus : result.bvecsPlus
    const n = scan.raw.nt
    files[name + '.bvec'] = strToU8([0, 1, 2].map(j => bvec.subarray(j * n, (j + 1) * n).join(' ')).join('\n') + '\n')
    files[name + '.bval'] = strToU8(scan.grad.bvals.join(' ') + '\n')
  }
  if (result.field) {
    for (const key of ['field', 'jacobian']) await add('sucor_' + key, outputVolume(scans[0], null, result[key], key))
  }
  if (result.affines) {
    const n = scans[0].raw.nt
    const rows = Array.from({ length: 16 }, (_, i) => Array.from({ length: n }, (_, v) => result.affines[v * 16 + i]).join(' '))
    files['eddy_affine.txt'] = strToU8(`# Array shape: (4, 4, ${n})\n${rows.join('\n')}\n`)
  }
  return new Blob([zipSync(files, { level: 0 })], { type: 'application/zip' })
}
