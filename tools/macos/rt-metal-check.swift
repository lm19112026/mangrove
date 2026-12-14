// rt-metal-check: Metal acceleration structures from the title's builder
// inputs, checked against a CPU reference (ray tracing on Metal, stage 2a;
// notes rt-2026-12-13.md).
//
// Reads the files `MANGROVE_RT_METAL_DUMP` writes (format in
// crates/mangrove-hle/src/modules/rt_metal.rs, `dump`): for every
// bottom-level build it makes an MTLPrimitiveAccelerationStructure (one
// triangle geometry per D3D12 geometry, its 3x4 transform applied), traces
// rays through it with an intersection query in a compute kernel and
// compares each ray with a brute-force CPU test of every triangle: hit or
// miss, distance, geometry and primitive. Top-level builds whose bottom
// levels are in the dump are made into an instance structure and checked
// the same way. Rehydrations (prebuilt structures loaded from the packs)
// are summarized. Nothing here reads or writes the title's files.
//
//   swiftc -O tools/macos/rt-metal-check.swift -o target/rt-metal-check
//   target/rt-metal-check <dump folder> [rays per structure]
//   target/rt-metal-check --selftest
//
// It uses the GPU: run it alone, like any GPU test. Exit status 1
// if any structure disagrees on more than 0.1 % of its rays (near-edge rays,
// where a watertight and a plain test may differ, do not count).
import Foundation
import Metal
import simd

// MARK: Dump files

struct Geometry {
  var kind: UInt32, flags: UInt32, vertexFormat: UInt32, indexFormat: UInt32
  var vertexCount: UInt32, indexCount: UInt32, stride: UInt64
  var transform: [Float]?  // 12, row-major 3x4
  var vertices: Data, indices: Data
}

struct Dump {
  var kind: UInt32, flags: UInt32, dest: UInt64, source: UInt64, count: UInt32
  var geometries: [Geometry] = []
  var blob = Data()
}

struct Reader {
  let d: Data
  var at = 0
  mutating func u32() throws -> UInt32 {
    guard at + 4 <= d.count else { throw Err.short }
    defer { at += 4 }
    return d.subdata(in: at..<at + 4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }
  }
  mutating func u64() throws -> UInt64 {
    guard at + 8 <= d.count else { throw Err.short }
    defer { at += 8 }
    return d.subdata(in: at..<at + 8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
  }
  mutating func blob() throws -> Data {
    let n = Int(try u64())
    guard at + n <= d.count else { throw Err.short }
    defer { at += n }
    return d.subdata(in: at..<at + n)
  }
}

enum Err: Error { case short, magic, format(String) }

func parse(_ data: Data) throws -> Dump {
  var r = Reader(d: data)
  guard data.prefix(4) == Data("MRTD".utf8) else { throw Err.magic }
  r.at = 4
  _ = try r.u32()  // version
  var d = Dump(kind: try r.u32(), flags: try r.u32(), dest: try r.u64(), source: try r.u64(), count: try r.u32())
  if d.kind == 1 {
    for _ in 0..<d.count {
      var g = Geometry(
        kind: try r.u32(), flags: try r.u32(), vertexFormat: try r.u32(), indexFormat: try r.u32(),
        vertexCount: try r.u32(), indexCount: try r.u32(), stride: try r.u64(), transform: nil,
        vertices: Data(), indices: Data())
      let t = try r.blob()
      if t.count == 48 { g.transform = t.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
      g.vertices = try r.blob()
      g.indices = try r.blob()
      d.geometries.append(g)
    }
  } else {
    d.blob = try r.blob()
  }
  return d
}

func half(_ h: UInt16) -> Float { Float(Float16(bitPattern: h)) }

/// A geometry's triangles as positions (3 per triangle), transformed;
/// nil and a reason for what this tool does not read.
func triangles(_ g: Geometry) -> ([SIMD3<Float>], String?) {
  if g.kind != 0 { return ([], "AABB geometry") }
  let n = Int(g.vertexCount), s = Int(g.stride)
  guard g.vertices.count >= max(0, (n - 1) * s) + 1 || n == 0 else { return ([], "vertices not readable") }
  var pos = [SIMD3<Float>](repeating: .zero, count: n)
  let ok: Bool = g.vertices.withUnsafeBytes { b -> Bool in
    for i in 0..<n {
      let o = i * s
      switch g.vertexFormat {
      case 6, 2:  // R32G32B32_FLOAT, R32G32B32A32_FLOAT
        guard o + 12 <= b.count else { return false }
        pos[i] = SIMD3(b.loadUnaligned(fromByteOffset: o, as: Float.self),
                       b.loadUnaligned(fromByteOffset: o + 4, as: Float.self),
                       b.loadUnaligned(fromByteOffset: o + 8, as: Float.self))
      case 16:  // R32G32_FLOAT
        guard o + 8 <= b.count else { return false }
        pos[i] = SIMD3(b.loadUnaligned(fromByteOffset: o, as: Float.self),
                       b.loadUnaligned(fromByteOffset: o + 4, as: Float.self), 0)
      case 10:  // R16G16B16A16_FLOAT
        guard o + 6 <= b.count else { return false }
        pos[i] = SIMD3(half(b.loadUnaligned(fromByteOffset: o, as: UInt16.self)),
                       half(b.loadUnaligned(fromByteOffset: o + 2, as: UInt16.self)),
                       half(b.loadUnaligned(fromByteOffset: o + 4, as: UInt16.self)))
      case 13:  // R16G16B16A16_SNORM
        guard o + 6 <= b.count else { return false }
        func sn(_ k: Int) -> Float { max(Float(b.loadUnaligned(fromByteOffset: o + k, as: Int16.self)) / 32767, -1) }
        pos[i] = SIMD3(sn(0), sn(2), sn(4))
      default:
        return false
      }
    }
    return true
  }
  if !ok { return ([], "vertex format \(g.vertexFormat)") }
  var idx: [Int] = []
  switch g.indexFormat {
  case 0: idx = Array(0..<n)
  case 57: idx = g.indices.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)).map(Int.init) }
  case 42: idx = g.indices.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)).map(Int.init) }
  default: return ([], "index format \(g.indexFormat)")
  }
  if g.indexFormat != 0 && idx.count < Int(g.indexCount) { return ([], "indices not readable") }
  idx = Array(idx.prefix(g.indexFormat == 0 ? n - n % 3 : Int(g.indexCount) - Int(g.indexCount) % 3))
  var out: [SIMD3<Float>] = []
  out.reserveCapacity(idx.count)
  for i in idx {
    // An index past the vertices: D3D12 leaves it undefined; such a triangle reads as degenerate here.
    var p = i < n ? pos[i] : SIMD3<Float>(repeating: .nan)
    if let t = g.transform {
      p = SIMD3(t[0] * p.x + t[1] * p.y + t[2] * p.z + t[3],
                t[4] * p.x + t[5] * p.y + t[6] * p.z + t[7],
                t[8] * p.x + t[9] * p.y + t[10] * p.z + t[11])
    }
    out.append(p)
  }
  return (out, nil)
}

// MARK: CPU reference

struct Hit { var t: Float; var geometry: Int32; var primitive: Int32; var nearEdge: Bool }

/// Closest hit of every triangle (Moller-Trumbore, both faces, t in (tmin, tmax]).
func cpuTrace(_ geoms: [[SIMD3<Float>]], _ o: SIMD3<Float>, _ d: SIMD3<Float>, _ tmin: Float, _ tmax: Float) -> Hit {
  var best = Hit(t: .infinity, geometry: -1, primitive: -1, nearEdge: false)
  for (gi, tris) in geoms.enumerated() {
    var k = 0
    while k + 2 < tris.count {
      let a = tris[k], b = tris[k + 1], c = tris[k + 2]
      let e1 = b - a, e2 = c - a
      let p = simd_cross(d, e2)
      let det = simd_dot(e1, p)
      if abs(det) > 1e-20 {
        let inv = 1 / det
        let s = o - a
        let u = simd_dot(s, p) * inv
        if u >= -1e-5 && u <= 1 + 1e-5 {
          let q = simd_cross(s, e1)
          let v = simd_dot(d, q) * inv
          if v >= -1e-5 && u + v <= 1 + 1e-5 {
            let t = simd_dot(e2, q) * inv
            if t > tmin && t <= tmax && t < best.t {
              let edge = min(u, v, 1 - u - v) < 1e-4
              best = Hit(t: t, geometry: Int32(gi), primitive: Int32(k / 3), nearEdge: edge)
            }
          }
        }
      }
      k += 3
    }
  }
  return best
}

// MARK: Metal

let kernels = """
#include <metal_stdlib>
using namespace metal;
using namespace raytracing;
struct R { packed_float3 o; float tmin; packed_float3 d; float tmax; };
struct H { float t; int geometry; int primitive; int instance; };
kernel void prim(primitive_acceleration_structure as [[buffer(0)]], device const R *rays [[buffer(1)]],
                 device H *hits [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  ray r(float3(rays[i].o), float3(rays[i].d), rays[i].tmin, rays[i].tmax);
  intersection_params p; p.force_opacity(forced_opacity::opaque);
  p.set_triangle_cull_mode(triangle_cull_mode::none);
  intersection_query<triangle_data> q(r, as, p);
  q.next();
  H h = { INFINITY, -1, -1, -1 };
  if (q.get_committed_intersection_type() == intersection_type::triangle) {
    h.t = q.get_committed_distance(); h.geometry = int(q.get_committed_geometry_id());
    h.primitive = int(q.get_committed_primitive_id()); h.instance = 0;
  }
  hits[i] = h;
}
kernel void inst(instance_acceleration_structure as [[buffer(0)]], device const R *rays [[buffer(1)]],
                 device H *hits [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  ray r(float3(rays[i].o), float3(rays[i].d), rays[i].tmin, rays[i].tmax);
  intersection_params p; p.force_opacity(forced_opacity::opaque);
  p.set_triangle_cull_mode(triangle_cull_mode::none);
  intersection_query<triangle_data, instancing> q(r, as, 0xFF, p);
  q.next();
  H h = { INFINITY, -1, -1, -1 };
  if (q.get_committed_intersection_type() == intersection_type::triangle) {
    h.t = q.get_committed_distance(); h.geometry = int(q.get_committed_geometry_id());
    h.primitive = int(q.get_committed_primitive_id()); h.instance = int(q.get_committed_instance_id());
  }
  hits[i] = h;
}
"""

struct RayIn { var o: (Float, Float, Float); var tmin: Float; var d: (Float, Float, Float); var tmax: Float }
struct HitOut { var t: Float; var geometry: Int32; var primitive: Int32; var instance: Int32 }

let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let lib = try! dev.makeLibrary(source: kernels, options: nil)
let primPSO = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "prim")!)
let instPSO = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "inst")!)

func run(_ cb: MTLCommandBuffer) -> Double {
  cb.commit(); cb.waitUntilCompleted()
  if let e = cb.error { print("  GPU error: \(e)") }
  return (cb.gpuEndTime - cb.gpuStartTime) * 1000
}

/// A primitive structure of `geoms` (positions, 3 per triangle), and the GPU ms its build took.
func buildPrimitive(_ geoms: [[SIMD3<Float>]], opaque: [Bool]) -> (MTLAccelerationStructure, Double, Int)? {
  var descs: [MTLAccelerationStructureTriangleGeometryDescriptor] = []
  for (k, tris) in geoms.enumerated() {
    let g = MTLAccelerationStructureTriangleGeometryDescriptor()
    var packed = [Float]()
    packed.reserveCapacity(tris.count * 3)
    for p in tris { packed += [p.x, p.y, p.z] }
    if packed.isEmpty { packed = [0, 0, 0, 0, 0, 0, 0, 0, 0] }
    g.vertexBuffer = dev.makeBuffer(bytes: packed, length: packed.count * 4, options: .storageModeShared)
    g.vertexStride = 12
    g.vertexFormat = .float3
    g.triangleCount = tris.count / 3
    g.opaque = opaque[k]
    descs.append(g)
  }
  if descs.isEmpty { return nil }
  let d = MTLPrimitiveAccelerationStructureDescriptor()
  d.geometryDescriptors = descs
  let sizes = dev.accelerationStructureSizes(descriptor: d)
  guard let s = dev.makeAccelerationStructure(size: sizes.accelerationStructureSize),
        let scratch = dev.makeBuffer(length: max(sizes.buildScratchBufferSize, 16), options: .storageModePrivate)
  else { return nil }
  let cb = queue.makeCommandBuffer()!
  let e = cb.makeAccelerationStructureCommandEncoder()!
  e.build(accelerationStructure: s, descriptor: d, scratchBuffer: scratch, scratchBufferOffset: 0)
  e.endEncoding()
  return (s, run(cb), sizes.accelerationStructureSize)
}

func gpuTrace(_ s: MTLAccelerationStructure, _ rays: [RayIn], instanced: Bool, uses: [MTLAccelerationStructure] = []) -> ([HitOut], Double) {
  let rb = dev.makeBuffer(bytes: rays, length: MemoryLayout<RayIn>.stride * rays.count, options: .storageModeShared)!
  let hb = dev.makeBuffer(length: MemoryLayout<HitOut>.stride * rays.count, options: .storageModeShared)!
  let cb = queue.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(instanced ? instPSO : primPSO)
  e.setAccelerationStructure(s, bufferIndex: 0)
  if !uses.isEmpty { e.useResources(uses, usage: .read) }
  e.setBuffer(rb, offset: 0, index: 1)
  e.setBuffer(hb, offset: 0, index: 2)
  e.dispatchThreads(MTLSize(width: rays.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  e.endEncoding()
  let ms = run(cb)
  let p = hb.contents().bindMemory(to: HitOut.self, capacity: rays.count)
  return (Array(UnsafeBufferPointer(start: p, count: rays.count)), ms)
}

// MARK: Rays and comparison

var rng = SystemRandomNumberGenerator()
func rf(_ a: Float, _ b: Float) -> Float { a < b ? Float.random(in: a..<b, using: &rng) : a }

func bounds(_ geoms: [[SIMD3<Float>]]) -> (SIMD3<Float>, SIMD3<Float>)? {
  var lo = SIMD3<Float>(repeating: .infinity), hi = -lo
  for t in geoms { for p in t where p.x.isFinite && p.y.isFinite && p.z.isFinite { lo = simd_min(lo, p); hi = simd_max(hi, p) } }
  return lo.x <= hi.x ? (lo, hi) : nil
}

/// Rays from a sphere around the box toward points in it (mostly hits),
/// a quarter of them in random directions from inside (some misses).
func makeRays(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>, _ n: Int) -> [RayIn] {
  let c = (lo + hi) / 2, r = max(simd_length(hi - lo) / 2, 1e-3)
  return (0..<n).map { k in
    let target = SIMD3(rf(lo.x, hi.x), rf(lo.y, hi.y), rf(lo.z, hi.z))
    var o: SIMD3<Float>, d: SIMD3<Float>
    if k % 4 == 3 {
      o = target
      d = simd_normalize(SIMD3(rf(-1, 1), rf(-1, 1), rf(-1, 1)) + 1e-3)
    } else {
      let a = rf(0, 6.2832), z = rf(-1, 1), s = (1 - z * z).squareRoot()
      o = c + 2 * r * SIMD3(cos(a) * s, sin(a) * s, z)
      d = simd_normalize(target - o)
    }
    return RayIn(o: (o.x, o.y, o.z), tmin: 1e-4 * r, d: (d.x, d.y, d.z), tmax: 4 * r)
  }
}

struct Tally { var rays = 0, hitBoth = 0, missBoth = 0, edge = 0, bad = 0, badT = 0, badId = 0 }

func compare(_ cpu: Hit, _ gpu: HitOut, scale: Float, _ tally: inout Tally) {
  tally.rays += 1
  let ch = cpu.geometry >= 0, gh = gpu.geometry >= 0
  if !ch && !gh { tally.missBoth += 1; return }
  if ch != gh { if ch && cpu.nearEdge { tally.edge += 1 } else { tally.bad += 1 }; return }
  tally.hitBoth += 1
  let tol = 1e-4 * max(scale, 1)
  if abs(cpu.t - gpu.t) > tol {
    if cpu.nearEdge { tally.edge += 1 } else { tally.bad += 1; tally.badT += 1 }
  } else if cpu.geometry != gpu.geometry || cpu.primitive != gpu.primitive {
    // Two triangles at the same distance (shared edges, duplicates): either is right.
    tally.badId += 1
  }
}

func ok(_ t: Tally) -> Bool { t.rays == 0 || Double(t.bad) / Double(t.rays) <= 0.001 }

func line(_ t: Tally) -> String {
  "rays \(t.rays): both hit \(t.hitBoth), both miss \(t.missBoth), near-edge differences \(t.edge), disagree \(t.bad) (distance \(t.badT)), same distance other triangle \(t.badId)"
}

// MARK: Checks

func checkBottom(_ name: String, _ d: Dump, rays n: Int) -> (Bool, [[SIMD3<Float>]]?, MTLAccelerationStructure?) {
  var geoms: [[SIMD3<Float>]] = [], opaque: [Bool] = []
  for (k, g) in d.geometries.enumerated() {
    let (t, why) = triangles(g)
    if let why { print("  \(name): geometry \(k) not checked: \(why)"); return (true, nil, nil) }
    geoms.append(t)
    opaque.append(g.flags & 1 != 0)
  }
  let tris = geoms.reduce(0) { $0 + $1.count / 3 }
  guard let (lo, hi) = bounds(geoms), let (s, buildMs, size) = buildPrimitive(geoms, opaque: opaque) else {
    print("  \(name): no triangles"); return (true, nil, nil)
  }
  // The CPU reference tests every triangle for every ray: fewer rays for big structures.
  let count = max(64, min(n, 200_000_000 / max(tris, 1)))
  let rays = makeRays(lo, hi, count)
  let (hits, traceMs) = gpuTrace(s, rays, instanced: false)
  var tally = Tally()
  let scale = simd_length(hi - lo)
  for (k, r) in rays.enumerated() {
    let o = SIMD3(r.o.0, r.o.1, r.o.2), dd = SIMD3(r.d.0, r.d.1, r.d.2)
    compare(cpuTrace(geoms, o, dd, r.tmin, r.tmax), hits[k], scale: scale, &tally)
  }
  let fine = ok(tally)
  print(String(format: "  %@: %d geometries, %d triangles, %.2f MB, build %.3f ms, %d rays %.3f ms: %@ -> %@",
               name, geoms.count, tris, Double(size) / 1e6, buildMs, count, traceMs, line(tally), fine ? "OK" : "MISMATCH"))
  return (fine, geoms, s)
}

func checkTop(_ name: String, _ d: Dump, bottoms: [UInt64: ([[SIMD3<Float>]], MTLAccelerationStructure)], rays n: Int) -> Bool {
  let count = Int(d.count)
  guard d.blob.count >= count * 64 else { print("  \(name): \(count) instances, descriptions not readable"); return true }
  struct Inst { var m: [Float]; var id: UInt32; var mask: UInt32; var flags: UInt32; var blas: UInt64 }
  let insts: [Inst] = d.blob.withUnsafeBytes { b in
    (0..<count).map { i in
      let o = i * 64
      let m = (0..<12).map { b.loadUnaligned(fromByteOffset: o + 4 * $0, as: Float.self) }
      let w0 = b.loadUnaligned(fromByteOffset: o + 48, as: UInt32.self)
      let w1 = b.loadUnaligned(fromByteOffset: o + 52, as: UInt32.self)
      return Inst(m: m, id: w0 & 0xFFFFFF, mask: w0 >> 24, flags: w1 >> 24, blas: b.loadUnaligned(fromByteOffset: o + 56, as: UInt64.self))
    }
  }
  let known = insts.filter { bottoms[$0.blas] != nil }
  let distinct = Set(insts.map(\.blas)).count
  print("  \(name): \(count) instances of \(distinct) bottom levels, \(known.count) with a dumped bottom level")
  if known.isEmpty { return true }
  var blasList: [MTLAccelerationStructure] = []
  var index: [UInt64: Int] = [:]
  for i in known where index[i.blas] == nil { index[i.blas] = blasList.count; blasList.append(bottoms[i.blas]!.1) }
  var descs = [MTLAccelerationStructureInstanceDescriptor](repeating: .init(), count: known.count)
  for (k, i) in known.enumerated() {
    // D3D12's 3x4 is row-major (rows of x, y, z); Metal's packed 4x3 is column-major.
    let m = i.m
    descs[k].transformationMatrix = MTLPackedFloat4x3(columns: (
      MTLPackedFloat3Make(m[0], m[4], m[8]), MTLPackedFloat3Make(m[1], m[5], m[9]),
      MTLPackedFloat3Make(m[2], m[6], m[10]), MTLPackedFloat3Make(m[3], m[7], m[11])))
    descs[k].options = .opaque
    descs[k].mask = 0xFF
    descs[k].accelerationStructureIndex = UInt32(index[i.blas]!)
  }
  let id = MTLInstanceAccelerationStructureDescriptor()
  id.instancedAccelerationStructures = blasList
  id.instanceCount = known.count
  id.instanceDescriptorBuffer = dev.makeBuffer(bytes: descs, length: MemoryLayout<MTLAccelerationStructureInstanceDescriptor>.stride * descs.count, options: .storageModeShared)
  let sizes = dev.accelerationStructureSizes(descriptor: id)
  let tlas = dev.makeAccelerationStructure(size: sizes.accelerationStructureSize)!
  let scratch = dev.makeBuffer(length: max(sizes.buildScratchBufferSize, 16), options: .storageModePrivate)!
  let cb = queue.makeCommandBuffer()!
  let e = cb.makeAccelerationStructureCommandEncoder()!
  e.build(accelerationStructure: tlas, descriptor: id, scratchBuffer: scratch, scratchBufferOffset: 0)
  e.endEncoding()
  let buildMs = run(cb)
  // World-space triangles of every known instance, for the reference (one "geometry" per instance and geometry).
  var world: [[SIMD3<Float>]] = [], owner: [(Int, Int)] = []
  for (k, i) in known.enumerated() {
    for (g, tris) in bottoms[i.blas]!.0.enumerated() {
      let m = i.m
      world.append(tris.map { p in SIMD3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
                                         m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
                                         m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]) })
      owner.append((k, g))
    }
  }
  guard let (lo, hi) = bounds(world) else { return true }
  let tris = world.reduce(0) { $0 + $1.count / 3 }
  let rays = makeRays(lo, hi, max(64, min(n, 200_000_000 / max(tris, 1))))
  let (hits, traceMs) = gpuTrace(tlas, rays, instanced: true, uses: blasList)
  var tally = Tally()
  for (k, r) in rays.enumerated() {
    let o = SIMD3(r.o.0, r.o.1, r.o.2), dd = SIMD3(r.d.0, r.d.1, r.d.2)
    var c = cpuTrace(world, o, dd, r.tmin, r.tmax)
    if c.geometry >= 0 { let (inst, g) = owner[Int(c.geometry)]; c.geometry = Int32(g); _ = inst }
    var h = hits[k]
    if h.geometry < 0 { h.geometry = -1 }
    compare(c, h, scale: simd_length(hi - lo), &tally)
  }
  let fine = ok(tally)
  print(String(format: "  %@ (as built from %d instances): build %.3f ms, %d rays %.3f ms: %@ -> %@",
               name, known.count, buildMs, rays.count, traceMs, line(tally), fine ? "OK" : "MISMATCH"))
  return fine
}

func checkFolder(_ dir: URL, rays: Int) -> Bool {
  let files = ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [])
    .filter { $0.pathExtension == "mrtd" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
  print("rt-metal-check: \(files.count) dump files in \(dir.path) on \(dev.name)")
  var all = true
  var bottoms: [UInt64: ([[SIMD3<Float>]], MTLAccelerationStructure)] = [:]
  var tops: [(String, Dump)] = []
  var rehydrated = 0, rehydratedHeaders: [String: Int] = [:]
  for f in files {
    guard let data = try? Data(contentsOf: f), let d = try? parse(data) else { print("  \(f.lastPathComponent): unreadable"); all = false; continue }
    switch d.kind {
    case 1:
      let (fine, geoms, s) = checkBottom(f.lastPathComponent, d, rays: rays)
      all = all && fine
      if let geoms, let s { bottoms[d.dest] = (geoms, s) }
    case 2: tops.append((f.lastPathComponent, d))
    case 3:
      rehydrated += 1
      let head = d.blob.prefix(16).map { String(format: "%02x", $0) }.joined()
      rehydratedHeaders[head.isEmpty ? "(unreadable)" : head, default: 0] += 1
    default: print("  \(f.lastPathComponent): kind \(d.kind)?")
    }
  }
  for (name, d) in tops { all = checkTop(name, d, bottoms: bottoms, rays: rays) && all }
  if rehydrated > 0 {
    print("  rehydrations: \(rehydrated); serialized starts (first 16 bytes) seen:")
    for (h, n) in rehydratedHeaders.sorted(by: { $0.value > $1.value }).prefix(8) { print("    \(h) x\(n)") }
  }
  print(all ? "rt-metal-check: all structures agree" : "rt-metal-check: MISMATCH")
  return all
}

// MARK: Self test: a dump of its own, as the hook writes it.

func selftest() -> Bool {
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent("rt-metal-selftest-\(getpid())")
  try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
  func blob(_ d: Data) -> Data { le(UInt64(d.count)) + d }
  func header(_ kind: UInt32, dest: UInt64, count: UInt32) -> Data {
    Data("MRTD".utf8) + le(UInt32(1)) + le(kind) + le(UInt32(0)) + le(dest) + le(UInt64(0)) + le(count)
  }
  // Two bottom levels: a grid mesh with 16-bit indices and a transform, and a triangle soup without indices.
  var f1 = header(1, dest: 0x1000, count: 2)
  var verts = Data(), idx = Data()
  let n = 40
  for y in 0...n { for x in 0...n {
    for v in [Float(x) / Float(n), Float(y) / Float(n), sin(Float(x) * 0.3) * 0.1, 7] { verts += withUnsafeBytes(of: v) { Data($0) } }
  } }
  for y in 0..<n { for x in 0..<n {
    let a = UInt16(y * (n + 1) + x), b = a + 1, c = a + UInt16(n + 1), d = c + 1
    for i in [a, b, c, b, d, c] { idx += le(i) }
  } }
  f1 += le(UInt32(0)) + le(UInt32(1)) + le(UInt32(2)) + le(UInt32(57)) + le(UInt32((n + 1) * (n + 1))) + le(UInt32(n * n * 6)) + le(UInt64(16))
  let tf: [Float] = [2, 0, 0, 1, 0, 2, 0, -1, 0, 0, 2, 0.5]
  f1 += blob(tf.withUnsafeBytes { Data($0) }) + blob(verts) + blob(idx)
  var soup = Data()
  for _ in 0..<(300 * 3) { for v in [rf(-1, 1), rf(-1, 1), rf(-1, 1)] { soup += withUnsafeBytes(of: v) { Data($0) } } }
  f1 += le(UInt32(0)) + le(UInt32(1)) + le(UInt32(6)) + le(UInt32(0)) + le(UInt32(900)) + le(UInt32(0)) + le(UInt64(12))
  f1 += blob(Data()) + blob(soup) + blob(Data())
  try! f1.write(to: dir.appendingPathComponent("blas-0000.mrtd"))
  // A top level of 5 instances of it.
  var inst = Data()
  for k in 0..<5 {
    let m: [Float] = [1, 0, 0, Float(k) * 3, 0, 1, 0, 0, 0, 0, 1, Float(k)]
    inst += m.withUnsafeBytes { Data($0) } + le(UInt32(k) | 0xFF00_0000) + le(UInt32(0)) + le(UInt64(0x1000))
  }
  try! (header(2, dest: 0x9000, count: 5) + blob(inst)).write(to: dir.appendingPathComponent("tlas-0000.mrtd"))
  return checkFolder(dir, rays: 4096)
}

let args = CommandLine.arguments
guard dev.supportsRaytracing else { print("no ray tracing on \(dev.name)"); exit(2) }
if args.count > 1 && args[1] == "--selftest" {
  exit(selftest() ? 0 : 1)
}
guard args.count > 1 else { print("usage: rt-metal-check <dump folder> [rays] | --selftest"); exit(2) }
let fine = checkFolder(URL(fileURLWithPath: args[1]), rays: args.count > 2 ? Int(args[2]) ?? 4096 : 4096)
exit(fine ? 0 : 1)
