// A workgroup owns an 8³ tile on the base operand's sample lattice.
// The one-cell halo on both sides supplies a conservative interpolation
// slope even when a ray starts exactly on a tile boundary.
@group(0) @binding(0) var<storage,read> records: array<vec4<f32>>;
@group(0) @binding(1) var base_field: texture_3d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var output_field: texture_storage_3d<rgba16float,write>;

fn base_distance(p: vec3<f32>) -> f32 {
    let grid = records[0];
    let band = records[1].w;
    let v = (p-grid.xyz)/grid.w;
    if (any(v < vec3<f32>(0.0)) || any(v >= vec3<f32>(448.0))) { return band; }
    let c = vec3<u32>(v/7.0);
    let key = c.x + 64u*(c.y + 64u*c.z);
    let page = textureLoad(base_field,vec3<i32>(i32(key&127u),i32((key>>7u)&127u),i32(key>>14u)),0);
    if (page.w <= 0.0) { return select(band,-band,page.w<0.0); }
    let uv = (page.xyz + (v - 7.0*vec3<f32>(c)) + 0.5)/vec3<f32>(textureDimensions(base_field));
    let d = textureSampleLevel(base_field,linear_sampler,uv,0.0)[u32(page.w)-1u];
    return clamp(d*grid.w,-band,band);
}

fn evaluate_surface(point:vec3<f32>) -> f32 {
    var p = point;
    var dabs: array<vec3<f32>,16>;
    var count = 0u;
    // At a dab, remember its distance at the current coordinate. Older
    // deformations only change the field that precedes that dab.
    for (var i=0u; i<u32(records[2].y); i++) {
        let start = 3u+3u*i;
        let sphere = records[start];
        let motion = records[start+1u];
        let plane = records[start+2u];
        let kind = u32(plane.w)>>3u;
        let axes = u32(plane.w)&7u;
        var displacement = vec3<f32>(0.0);
        var closest = 1e30;
        for (var mask=0u; mask<=axes; mask++) {
            if ((mask & ~axes)!=0u) { continue; }
            let signs = select(vec3<f32>(1.0),vec3<f32>(-1.0),
                (vec3<u32>(mask)&vec3<u32>(1u,2u,4u))!=vec3<u32>(0u));
            let center = select(sphere.xyz,2.0*plane.xyz-sphere.xyz,signs<vec3<f32>(0.0));
            let v = p-center;
            let r2 = dot(v,v);
            if (kind>=2u) { closest = min(closest,r2); continue; }
            let w = max(0.0,1.0-r2/(sphere.w*sphere.w));
            let dir = signs*motion.xyz;
            let delta = select(-dir,(v-dir*dot(v,dir))*motion.w,kind==1u);
            displacement += delta*(w*w);
        }
        if (kind>=2u) {
            dabs[count] = vec3<f32>(sqrt(closest)-sphere.w,motion.w,select(1.0,-1.0,kind==3u));
            count++;
        } else { p+=displacement; }
    }
    var d = base_distance(p);
    for (var i=count; i>0u; i--) {
        let dab = dabs[i-1u];
        let a = d*dab.z;
        var blend = 0.0;
        if (dab.y>0.0) {
            let h = max(0.0,dab.y-abs(a-dab.x));
            blend = 0.25*h*h/dab.y;
        }
        d = (min(a,dab.x)-blend)*dab.z;
    }
    return quantizeToF16(clamp(d,-records[1].w,records[1].w));
}

var<workgroup> samples: array<f32,1331>;
var<workgroup> peak: atomic<u32>;

@compute @workgroup_size(128)
fn bake_surface(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = group.x+u32(records[2].x);
    let size = vec2<u32>(records[2].zw);
    let start = 8u*vec3<u32>(index%size.x,(index/size.x)%size.y,index/(size.x*size.y));
    for (var i=lane; i<1331u; i+=128u) {
        let local = vec3<u32>(i%11u,(i/11u)%11u,i/121u);
        let point = records[1].xyz+(vec3<f32>(start+local)-1.0)*records[0].w;
        samples[i]=evaluate_surface(point);
    }
    workgroupBarrier();
    // Trilinear partial derivatives are convex combinations of edge
    // differences. The ray marcher already includes the sqrt(3) factor.
    var slope = records[0].w;
    for (var i=lane; i<1331u; i+=128u) {
        let d = samples[i];
        if (i%11u<10u) { slope=max(slope,abs(d-samples[i+1u])); }
        if ((i/11u)%11u<10u) { slope=max(slope,abs(d-samples[i+11u])); }
        if (i<1210u) { slope=max(slope,abs(d-samples[i+121u])); }
    }
    atomicMax(&peak,bitcast<u32>(slope));
    workgroupBarrier();
    let bound = 1.002*bitcast<f32>(atomicLoad(&peak))/records[0].w;
    for (var i=lane; i<512u; i+=128u) {
        let c = vec3<u32>(i%8u,(i/8u)%8u,i/64u);
        let d = samples[133u+c.x+11u*c.y+121u*c.z];
        textureStore(output_field,vec3<i32>(start+c),vec4<f32>(d,bound,0.0,0.0));
    }
}
