# Static fiber grooming

Run Python with NumPy and the package root on sys.path. Use the same local
coordinate frame and distance unit throughout. Faces are triangle indices.
Density is a scalar or one weight per triangle.

    from operators.fiber import follicles, grow
    roots, normals, ids, bary = follicles(vertices, faces, vertex_normals,
                                        2000, density, seed=31)
    curves, report = grow(roots, normals, flow, lengths, lift=0.3,
                          project=nearest_surface, persistence=8,
                          gravity=(0,-0.004,0), steps=32)

The example uses millimeters with Y up. flow(points, progress) returns desired
directions, nonparallel to the normals at the roots. Progress is in [0,1].
Lengths, lift in radians, clearance and persistence accept per-root arrays.
curl(points, progress) adds variation to the desired direction. The nearest
surface callback returns points and outward unit normals on the support.
Keep ids and bary with the original triangle indexing to recover roots.

For packing, pass a positive cell size in mesh units and positive pressure.
Density is evaluated on the sampled points. Resolution and sampling density
affect repulsion. This is a static approximation with no time integration,
pairwise collision guarantee or continuous segment collision. contacts counts
last-pass corrections. Strain is absolute relative segment length error.
worst_fiber and worst_segment are zero-based. Inspect large deviations.

For dense rendering, distribution.branch generates children and
portrait_relief.attach_roots reseats roots. Children do not inherit collision
checks. portrait_relief.fibers writes Blender curves in millimeters.

## Local grouping and curl

Use local_clumps(paths, guides, radius=..., windows=4, strength=0.5)
on equally sampled curves. Overlapping windows choose nearby guides at
matching normalized progress. The alignment cutoff filters opposing tangents.
Attraction fades to zero at radius and acts across the strand. Strength may
be scalar or broadcast over fibers and samples. Use sparse guides first,
then denser ones with a smaller radius.

curl_layers(paths, [(wavelength, amplitude, correlation_length)], seed=0,
envelope=...) uses arc distance in mesh units. Nearby roots share phase.
Ramp the envelope up from zero for a smooth root tangent. Both operations
pin roots but can change length and clearance. Check contact again after
styling and after generating child strands.
