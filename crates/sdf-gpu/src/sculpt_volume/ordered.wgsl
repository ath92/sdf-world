// Geometry-only selections reuse the material binding. The worker emits
// world and local 24³ tables, with a second local table for wide brush blends.
fn ordered_vec(i: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(hit_materials[i], hit_materials[i+1u],
        hit_materials[i+2u], hit_materials[i+3u]));
}

struct OrderedCell {
    pc: u32,
    step: f32,
    reach: f32,
}

fn ordered_block(p: vec3<f32>, base: u32, variant: u32) -> OrderedCell {
    let v = (p - ordered_vec(base).xyz) * ordered_vec(base+4u).xyz;
    let side = select(24u,hit_materials[27u],hit_materials[27u] != 0u);
    let c = vec3<u32>(clamp(v,vec3<f32>(0.0),vec3<f32>(f32(side-1u))));
    let cell = c.x + side*(c.y + side*c.z);
    let pc = hit_materials[hit_materials[base+3u]+cell+13824u*variant];
    let steps = hit_materials[select(30u,31u,base == 20u)];
    if (steps == 0u) { return OrderedCell(pc,1.0,1e15); }
    // A mapped ray can bend. The inscribed ball is valid in every
    // direction up to the nearest face, including half the pruning halo.
    let f = v - vec3<f32>(c);
    let margin = min(f,1.0-f) / ordered_vec(base+4u).xyz;
    let reach = max(0.0,min(margin.x,min(margin.y,margin.z))+0.001);
    return OrderedCell(pc,bitcast<f32>(hit_materials[steps+cell]),reach);
}

fn ordered_shape(op: u32, i: u32, p: vec3<f32>) -> f32 {
    let v = vec4<f32>(p, 1.0);
    var q = vec3<f32>(dot(ordered_vec(i), v), dot(ordered_vec(i+4u), v), dot(ordered_vec(i+8u), v));
    if (op == 16u) {
        let grid = ordered_vec(i+12u);
        let band = bitcast<f32>(hit_materials[i+16u]);
        let coord = (q-grid.xyz)/grid.w;
        if (any(coord < vec3<f32>(0.0)) || any(coord >= vec3<f32>(448.0))) { return band; }
        let cell = vec3<u32>(coord/7.0);
        let key = cell.x+64u*(cell.y+64u*cell.z);
        let page = textureLoad(sculpt_source,vec3<i32>(selection_page(key)),0);
        if (page.w <= 0.0) { return select(band,-band,page.w < 0.0); }
        return clamp(selection_distance(page,coord-7.0*vec3<f32>(cell))*grid.w,-band,band);
    }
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

fn ordered_distance(point: vec3<f32>) -> vec4<f32> {
    var brick_reach = 1e15;
    var brick_slope = 1.0;
    let world = point + params.focus.xyz;
    let scale = sculpt_params.regions[0].grid.w;
    var p = world;
    var mapped = world;
    var local_input = world;
    let outer = ordered_block(p,12u,0u);
    var pc = outer.pc;
    var step = outer.step;
    var reach = outer.reach;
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
        if (op == 15u) {
            // Rigid or reflected part frame. Transform displacement as a
            // vector so it composes with any parent inverse maps.
            let a = ordered_vec(arg);
            let b = ordered_vec(arg+4u);
            let c = ordered_vec(arg+8u);
            let rows = mat3x3<f32>(a.xyz,b.xyz,c.xyz);
            let q = p * rows + vec3<f32>(a.w,b.w,c.w);
            let address = hit_materials[arg+12u];
            if (address == 0xffffffffu) {
                let grid = ordered_vec(arg+13u);
                let uv = (q/grid.w-grid.xyz+0.5)/vec3<f32>(textureDimensions(part_displacement));
                p += rows*textureSampleLevel(part_displacement,sculpt_sampler,uv,0.0).xyz;
            } else {
                p += rows * (deform_map(q,address)-q);
            }
        } else if (op == 16u && hit_materials[6u] == 1u) {
            let v = vec4<f32>(p,1.0);
            let q = vec3<f32>(dot(ordered_vec(arg),v),dot(ordered_vec(arg+4u),v),dot(ordered_vec(arg+8u),v));
            let h = ordered_vec(arg+12u).w;
            let grid = (q-ordered_vec(arg+16u).yzw)/h;
            let extent = vec3<f32>(textureDimensions(part_displacement));
            let gap = max(1.0-grid,grid-(extent-2.0));
            let outside = max(gap.x,max(gap.y,gap.z));
            if (outside<=0.0) {
                let offset = grid-8.0*floor(grid/8.0);
                let reach = min(offset+1.0,9.0-offset);
                brick_reach = min(brick_reach,h*min(reach.x,min(reach.y,reach.z)));
                brick_slope = max(brick_slope,textureLoad(part_displacement,vec3<i32>(grid),0).y);
                stack[sp] = textureSampleLevel(part_displacement,sculpt_sampler,(grid+0.5)/extent,0.0).x;
            } else {
                // Both lattices coincide on the identity halo.
                brick_reach = min(brick_reach,h*(outside+0.5));
                stack[sp] = ordered_shape(op,arg,p);
            }
            sp++;
        } else if (op >= 10u) {
            stack[sp] = ordered_shape(op,arg,p);
            sp++;
        } else if (op == 6u) {
            let index = arg & 7u;
            let r = sculpt_params.regions[index];
            p = (point + (mapped - world)) * instance_rows(index) + vec3<f32>(r.warp.w,r.motion.w,r.scale.w);
            local_input = p;
            resume = pc;
            stop = end;
            let inner = ordered_block(p,20u,arg >> 3u);
            pc = inner.pc;
            step = min(step,outer.step * inner.step);
            reach = min(reach,inner.reach * scale * outer.step);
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
            if (resume != 0u) {
                p = local_input;
            } else {
                mapped = deform_map(world, arg);
                p = mapped;
            }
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
    let band = select(0.25, bitcast<f32>(hit_materials[4u]),hit_materials[27u] != 0u);
    let distance = clamp(stack[0],-band,band);
    // Bound every occurrence, including reflected copies and points
    // displaced by subsequent analytic maps. Only the baked slope resets.
    var cap = 1e15;
    if (brick_reach<1e15) {
        cap = min(brick_reach,distance/brick_slope)*bitcast<f32>(hit_materials[55u]);
    }
    return vec4<f32>(distance,step,reach,cap);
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
        let field = ordered_distance(p+epsilon*offset);
        let d = field.x;
        if (sample == 0u && d > epsilon) {
            // Outside the warp, keep the ordinary step up to its support.
            // Within it, use the inverse Lipschitz bound of all active maps.
            let gap = max(lower - p, p - high);
            var outside = max(gap.x, max(gap.y, gap.z));
            let local = sculpt_params.regions[1];
            if (local.grid.w > 0.0) {
                let g = max(local.grid.xyz - p, p - local.disk.xyz);
                outside = min(outside, max(g.x,max(g.y,g.z)));
            }
            let global_step = min(d, max(outside, d * upper.w));
            let cell_step = min(d * field.y, field.z);
            // Account for trilinear interpolation on a sampled operand.
            let safety = select(0.95,0.55,hit_materials[27u]!=0u && hit_materials[3u]!=0u);
            t += safety * min(field.w,max(global_step,cell_step));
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
