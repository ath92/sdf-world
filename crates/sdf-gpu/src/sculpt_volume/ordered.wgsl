// Geometry-only selections reuse the material binding. The worker emits
// world and local 24³ tables, with a second local table for wide brush blends.
fn ordered_vec(i: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(hit_materials[i], hit_materials[i+1u],
        hit_materials[i+2u], hit_materials[i+3u]));
}

fn ordered_block(p: vec3<f32>, base: u32, variant: u32) -> u32 {
    let v = (p - ordered_vec(base).xyz) * ordered_vec(base+4u).xyz;
    let c = vec3<u32>(clamp(v,vec3<f32>(0.0),vec3<f32>(23.0)));
    let cell = c.x + 24u*c.y + 576u*c.z;
    return hit_materials[hit_materials[base+3u]+cell+13824u*variant];
}

fn ordered_shape(op: u32, i: u32, p: vec3<f32>) -> f32 {
    let v = vec4<f32>(p, 1.0);
    var q = vec3<f32>(dot(ordered_vec(i), v), dot(ordered_vec(i+4u), v), dot(ordered_vec(i+8u), v));
    var kind = op;
    if (op >= 20u) {
        let pitch = ordered_vec(i+16u).xyz;
        let packed = hit_materials[i+19u];
        let extent = vec3<f32>(vec3<u32>(packed, packed >> 8u, packed >> 16u) & vec3<u32>(255u));
        q -= clamp(floor(q/pitch+vec3<f32>(0.5)), -extent, extent)*pitch;
        kind -= 10u;
    }
    let a = ordered_vec(i+12u);
    switch kind {
        case 10u: { return length(q)-a.x; }
        case 11u: {
            let b = ordered_vec(i+16u);
            let d = q-a.xyz;
            return length(d - b.xyz*clamp(dot(d,b.xyz)*b.w,0.0,1.0))-a.w;
        }
        case 12u: {
            let d = abs(q)-a.xyz;
            return length(max(d,vec3<f32>(0.0)))+min(max(d.x,max(d.y,d.z)),0.0)-a.w;
        }
        case 13u: {
            let d = vec2<f32>(length(q.xz),abs(q.y))-a.xy;
            return length(max(d,vec2<f32>(0.0)))+min(max(d.x,d.y),0.0);
        }
        default: { return length(vec2<f32>(length(q.xz)-a.x,q.y))-a.y; }
    }
}

fn ordered_distance(point: vec3<f32>) -> f32 {
    let world = point + params.focus.xyz;
    let scale = sculpt_params.regions[0].grid.w;
    var p = world;
    var mapped = world;
    var pc = ordered_block(p,12u,0u);
    var end = pc+1u+2u*hit_materials[pc];
    pc++;
    var stack: array<f32,32>;
    var sp = 0u;
    // The local program cannot itself issue a call.
    var resume = 0u;
    var stop = 0u;
    loop {
        if (pc >= end) {
            if (resume == 0u) { break; }
            stack[sp-1u] *= scale;
            p = mapped;
            pc = resume;
            end = stop;
            resume = 0u;
            continue;
        }
        let op = hit_materials[pc];
        let arg = hit_materials[pc+1u];
        pc += 2u;
        if (op >= 10u) {
            stack[sp] = ordered_shape(op,arg,p);
            sp++;
        } else if (op == 6u) {
            let index = arg & 7u;
            let r = sculpt_params.regions[index];
            p = (point + (mapped - world)) * instance_rows(index) + vec3<f32>(r.warp.w,r.motion.w,r.scale.w);
            resume = pc;
            stop = end;
            pc = ordered_block(p,20u,arg >> 3u);
            end = pc+1u+2u*hit_materials[pc];
            pc++;
        } else if (op == 7u) {
            stack[sp-1u] = -stack[sp-1u];
        } else if (op == 8u) {
            stack[sp] = bitcast<f32>(arg);
            sp++;
        } else if (op == 9u) {
            // Each map is absolute. A later stroke may use another map
            // or identity even when the previous operand was deformed.
            mapped = deform_map(world, arg);
            p = mapped;
        } else {
            sp--;
            let a = stack[sp-1u];
            let b = stack[sp];
            let radius = bitcast<f32>(arg);
            let k = select(radius,-radius*scale,radius<0.0);
            if (op == 0u || op == 3u) {
                stack[sp-1u] = smooth_min(a,b,k);
            } else {
                stack[sp-1u] = smooth_max(a,select(b,-b,op == 1u || op == 4u),k);
            }
        }
    }
    // Programs are equivalent within this interval. Saturated distances
    // must never advance a ray farther than the proven range.
    return clamp(stack[0],-0.25,0.25);
}

fn trace_ordered(ro: vec3<f32>, rd: vec3<f32>, lo: f32, end: f32) -> Hit {
    var t = lo;
    let h = sculpt_params.regions[0].disk.w;
    let epsilon = min(0.04*h, params.misc.z);
    let lower = ordered_vec(48u).xyz - params.focus.xyz;
    let upper = ordered_vec(52u);
    let high = upper.xyz - params.focus.xyz;
    // Keep a single interpreter in the compiled ray loop. Four
    // tetrahedral samples supply the gradient after the first hit.
    var normal = vec3<f32>(0.0);
    var offset = vec3<f32>(0.0);
    var sample = 0u;
    var distance = 0.0;
    for (var i = 0u; i < 516u && t < end; i++) {
        let p = ro + rd*t;
        let d = ordered_distance(p+epsilon*offset);
        if (sample == 0u && d > epsilon) {
            // Outside the warp, keep the ordinary step up to its support.
            // Within it, use the inverse Lipschitz bound of all active maps.
            let gap = max(lower - p, p - high);
            let outside = max(gap.x, max(gap.y, gap.z));
            t += 0.95 * min(d, max(outside, d * upper.w));
            continue;
        }
        normal += offset*d;
        switch sample {
            case 0u: { distance=d; offset=vec3<f32>(1,-1,-1); }
            case 1u: { offset=vec3<f32>(-1,-1,1); }
            case 2u: { offset=vec3<f32>(-1,1,-1); }
            case 3u: { offset=vec3<f32>(1,1,1); }
            default: {
                return Hit(true,t,p,select(-rd,normalize(normal),dot(normal,normal)>1e-20),
                    i+1u,distance,0u,EMPTY,h,0.0,false,vec3<f32>(0.0),-h);
            }
        }
        sample++;
    }
    return miss(0u);
}
