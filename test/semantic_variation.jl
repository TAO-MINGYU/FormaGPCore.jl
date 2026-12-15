module SemanticVariationTests
using FormaGPCore, Random, Test
const SR = FormaGPCore.SymbolicRegression
const V = SR.SemanticVariationModule

@testset "Semantic variation preserves training coordinates and native scoring" begin
    X = 2 .* rand(Xoshiro(571), 6, 256) .- 1
    y = 0.45 .+ 2.7 .* sin.(1.76 .* X[4,:]) .* exp.(-0.36 .* X[1,:])
    data = SR.Dataset(X, y)
    opts = SR.Options(;binary_operators=(+, -, *, /), unary_operators=(sin, cos, exp, log, sqrt),
        formula_type=:empirical, optimizer_algorithm="LeastSquaresBFGS", deterministic=true,
        save_to_file=false, input_stream=devnull)
    SR.update_baseline_loss!(data,opts)
    ctx = V.variation_context(data,opts,30,Xoshiro(12))
    @test ctx !== nothing
    first = V.unary(:sin,V.affine(:scale,V.terminal(4),2.0))
    second = V.unary(:exp,V.affine(:scale,V.terminal(1),-0.5))
    genes = [V.binary(:multiply,first,second)]
    large = V.unary(:exp,V.affine(:offset,V.terminal(4),708.0))
    @test all(isfinite,V.phenotype(ctx.pool.sample.X,large,Float64[],0))
    @test V.evaluate_child(ctx.pool.sample,[first,second,large]) === nothing
    child = V.evaluate_child(ctx.pool.sample,genes)
    @test child.loss > 1e-8
    refined = V.improve_child(ctx.pool.sample,child,20)
    @test refined.loss < 1e-24
    tree = V.materialize(ctx,refined,data,opts)
    pred, complete = SR.eval_tree_array(tree,X,opts)
    @test complete && pred ≈ y
    parent = SR.PopMember(data,tree,opts;deterministic=true)
    original = copy(parent.tree)
    for i in 1:4
        offspring, work = V.semantic_variation!(ctx,parent,data,opts,Xoshiro(i))
        @test work > 0
        @test offspring !== nothing
        @test isequal(parent.tree,original)
    end
    @test V.variation_context(data,opts,5,Xoshiro(1)) === nothing
end

@testset "Interaction screening retains hidden pairs in original coordinates" begin
    rng = Xoshiro(2571)
    X = 2 .* rand(rng,512,56) .- 1
    X[:,10] .= 3
    y = 8 .* X[:,41] .+ X[:,11] .* X[:,36] .+ 0.08 .* X[:,7].^2
    ids = [7,11,36,41]
    @test V.interaction_features(X,y) == ids
    perm = randperm(rng,56)
    Xp = X[:,perm] .* transpose(10 .^ range(-4.0,4.0;length=56))
    @test sort(perm[V.interaction_features(Xp,y)]) == ids
    @test V.interaction_features(X,X[:,5] .* X[:,28]) == [5,28]
    @test V.interaction_features(X,ones(512)) == Int[]
    mixed = sin.(2.2 .* X[:,3] .+ X[:,42]) .+ X[:,26] .* X[:,40]
    @test V.interaction_features(X,mixed) == [3,26,40,42]
    wide = hcat(X,X[:,1:45] .+ randn(rng,512,45))
    @test 3 in V.interaction_features(wide,X[:,3]; rng=Xoshiro(641))
    @test V.interaction_features(wide,X[:,3]) == [3]
    for T in (Float32,Float64)
        data = SR.Dataset(T.(permutedims(X)),T.(y))
        opts = SR.Options(;binary_operators=(+,-,*,/),unary_operators=(sin,cos),
            optimizer_algorithm="BFGS",formula_type=:empirical,save_to_file=false)
        SR.update_baseline_loss!(data,opts)
        ctx = V.variation_context(data,opts,36,Xoshiro(9))
        @test ctx !== nothing
        @test [Int(t.value) for t in ctx.pool.leaves] == ids
        @test ctx.branches !== nothing
        expanded = V.branch_population(Xoshiro(78),ctx.pool,V.Gene[];expand=true)
        x = first(ctx.pool.leaves)
        square = V.binary(:multiply,x,x)
        @test any(t -> t.op === :multiply && (t.a == square || t.b == square),expanded)
        @test any(t -> t.op === :sin && t.a.op === :phase && t.a.a.op === :scale && t.a.a.a == square,expanded)
        @test V.variation_context(data,opts,16,Xoshiro(9)).branches === nothing
        parent_tree = SR.create_expression(SR.Node(T;feature=41),opts,data)
        parent = SR.PopMember(data,parent_tree,opts;deterministic=true)
        child, work = V.semantic_variation!(ctx,parent,data,opts,Xoshiro(571))
        @test work > 0 && ctx.branches.visits == 1
        @test child !== nothing
        if child !== nothing
            @test all(t -> t.degree > 0 || t.constant || t.feature in ids, V.get_tree(child))
            prediction, complete = SR.eval_tree_array(child,data.X,opts)
            @test complete && isapprox(prediction,data.y; rtol=32eps(T))
        end
        nofit = SR.Options(;binary_operators=(+,*),unary_operators=(sin,),
            should_optimize_constants=false,save_to_file=false)
        @test V.variation_context(data,nofit,36,Xoshiro(9)) === nothing
    end
end

@testset "Sparse offspring refit retained terms under observation noise" begin
    rng = Xoshiro(314)
    X = randn(rng,384,8)
    A = hcat(ones(384),X)
    y = 0.9 .+ 1.7 .* X[:,4] .- 0.5 .* X[:,7] .+ 0.08 .* randn(rng,384)
    w = V.sparse_projection(A,y,V.terminal.(1:8))
    ids = [1,5,8]
    @test findall(!iszero,w) == ids
    @test w[ids] ≈ A[:,ids] \ y
    duplicate = hcat(A,A[:,5])
    w2 = V.sparse_projection(duplicate,y,V.terminal.(1:9))
    @test duplicate*w2 ≈ A*w
    @test count(!iszero,w2) == 3
    for degree in (0,1,2)
        sample = V.fitness_sample(X,y,[4,7]; degree)
        @test length(sample.basis) == (0,2,5)[degree+1]
        @test size(sample.Q,1) == length(y)
    end
end

@testset "Frontier risk balances evidence against additional complexity" begin
    loss = [1.,0.012,0.0102,0.0101]
    sizes = [1,5,12,26]
    @test SR.frontier_risk_index(loss,sizes,64) == 2
    @test SR.frontier_risk_index(loss,sizes,512) == 3
    @test SR.frontier_risk_index(loss,sizes,4096) == 3
    @test SR.frontier_risk_index(loss,sizes,4096; explore=true) == 4
    @test SR.frontier_risk_index(loss,sizes,16384) == 4
    @test SR.frontier_risk_index(10 .* loss,sizes,512) == 3
    @test SR.frontier_risk_index([1.,1e-18,0.],[1,5,10],512) === nothing
    @test SR.frontier_risk_index([1.,.01],[1,5],512) === nothing
end

@testset "Noise estimates distinguish changing spread from isolated errors" begin
    rng = Xoshiro(8435)
    for T in (Float32,Float64)
        X = randn(rng,T,2,768)
        ordinary = randn(rng,768)
        bursts = copy(ordinary)
        bursts[1:16] .*= 30
        coords = Matrix{Float64}(transpose(X))
        w = V.residual_weights(coords,bursts)
        @test sum(abs2,w) ≈ length(w)
        @test sum(w[1:16])/16 < 0.75
        @test V.residual_weights(coords,zeros(768)) === nothing
        skewed = T.(ordinary.^2 .- 1)
        @test V.residual_weights(coords,skewed) === nothing
        @test V.residual_weights(coords,-skewed) === nothing
        spread = ordinary .* (0.2 .+ coords[:,1].^2)
        w = V.residual_weights(coords,spread)
        @test sum(w[abs.(coords[:,1]).>1.5].^2) < count(>(1.5),abs.(coords[:,1]))
        y = 2 .* X[1,:] .+ T(0.1) .* T.(ordinary)
        data = SR.Dataset(X,y)
        opts = SR.Options(;binary_operators=(+,*),unary_operators=(sin,),
            formula_type=:empirical,save_to_file=false,deterministic=true)
        SR.update_baseline_loss!(data,opts)
        x = SR.Node(T;feature=1)
        line = SR.Node(;op=2,l=SR.Node(;val=T(2)),r=x)
        shifted = SR.Node(;op=1,l=copy(line),r=SR.Node(;val=T(0.005)))
        front = [SR.PopMember(data,SR.create_expression(t,opts,data),opts;deterministic=true)
                 for t in (line,shifted)]
        trees = [copy(m.tree) for m in front]
        @test SR.noise_risk_index(front,X,y,opts) == 1
        @test all(isequal(t,m.tree) for (t,m) in zip(trees,front))
        @test SR.noise_risk_index(front[1:1],X,y,opts) === nothing
        @test SR.noise_risk_index(front,X[:,1:16],y[1:16],opts) === nothing
    end
end

@testset "Robust selection preserves the native archive and loss ordering" begin
    for T in (Float32,Float64)
        X = reshape(T.(range(-1,1;length=400)),1,:)
        x = vec(X)
        y = T(2) .* x .+ T(0.003) .* sin.(T(41) .* x)
        y[1:7] .+= 2
        opts = SR.Options(;binary_operators=(+,*),unary_operators=(sin,),
            formula_type=:empirical,save_to_file=false,deterministic=true,
            optimizer_algorithm="LeastSquaresBFGS")
        data = SR.Dataset(X,y)
        SR.update_baseline_loss!(data,opts)
        a = sum(x .* y) / sum(abs2,x)
        line = SR.Node(;op=2,l=SR.Node(;val=a),r=SR.Node(T;feature=1))
        shifted = SR.Node(;op=1,l=copy(line),r=SR.Node(;val=sum(y)/length(y)))
        hall = SR.HallOfFame(opts,data)
        for tree in (line,shifted)
            member = SR.PopMember(data,SR.create_expression(tree,opts,data),opts;deterministic=true)
            SR.update_hall_of_fame!(hall,member,data,opts)
        end
        front = SR.calculate_pareto_frontier(hall)
        raw = deepcopy(front)
        @test length(front) == 2
        @test V.noise_risk_index(front,X,y,opts;refit=true) == 1
        @test front[2].loss == raw[2].loss < front[1].loss
        @test front[1].loss <= (1 + sqrt(2/length(y))) * raw[1].loss
        @test front[1].loss ≈ last(SR.eval_cost(data,front[1],opts))
        @test all(isequal(u.tree,v.tree) for (u,v) in zip(SR.calculate_pareto_frontier(hall),raw))
        w = V.residual_weights(transpose(X), y .- a .* x)
        d = V.refinement_data(X,y,w,opts,T)
        candidate = V.refit_member(raw[1],d,zero(T),Inf,opts)
        @test abs(first(first(V.get_scalar_constants(candidate.tree)))-2) < abs(a-2)
        @test V.refit_member(raw[1],d,zero(T),raw[1].loss,opts) === raw[1]
        @test last(SR.noise_recommendation(hall,X,y,opts,["x1"])) == front[1].loss
    end
end

@testset "Linearized deletion error includes row leverage" begin
    X = reshape(collect(range(-1,1;length=100)),1,:)
    x = vec(X)
    y = 1.7 .* x .+ 0.015 .* cos.(9 .* x)
    coef = sum(x.*y)/sum(abs2,x)
    opts = SR.Options(;binary_operators=(+,*),unary_operators=(sin,),
        formula_type=:empirical,save_to_file=false)
    data = SR.Dataset(X,y)
    tree = SR.Node(;op=2,l=SR.Node(;val=coef),r=SR.Node(Float64;feature=1))
    model = SR.create_expression(tree,opts,data)
    prediction = x .* coef
    errors = prediction .- y
    risk,peak,rank = V.deletion_risk(model,X,prediction,errors,ones(100),opts)
    held = map(eachindex(x)) do i
        keep = eachindex(x) .!= i
        x[i] * sum(x[keep].*y[keep])/sum(abs2,x[keep]) - y[i]
    end
    @test rank == 1
    @test peak ≈ maximum(abs2,x)/sum(abs2,x) rtol=1e-6
    @test risk ≈ sum(abs2,held)/length(held) rtol=1e-6
    @test first(V.get_scalar_constants(model)) == [coef]
end

@testset "Conditional factor alternatives preserve the other branches" begin
    rng = Xoshiro(734)
    X = 2 .* rand(rng,249,4) .- 1
    a,b,c,d = V.terminal.(1:4)
    s = V.unary(:sin,V.affine(:scale,a,1.35))
    t = V.binary(:multiply,s,b)
    y = X[:,2] .* sin.(1.35 .* X[:,1]) .* exp.(0.68 .* X[:,3]) .+ 0.17 .* X[:,4]
    f = V.fitness_sample(X,y,1:4;degree=0)
    pool = V.mating_pool(f,1:4,[:exp],V.Gene[],32)
    child = V.evaluate_child(f,[t,d])
    original = copy(child.p)
    best = V.refine_factors(rng,pool,child,1e-6)
    @test best.loss < child.loss * 0.01
    @test child.p == original
    @test sum(g->g.nodes+3,best.genes) <= 32
    @test V.product_factors!(V.Gene[],V.binary(:multiply,t,c)) == [s,b,c]
end

@testset "Small projection solves retain pivot order and rank handling" begin
    rng = Xoshiro(601)
    for (m,k) in ((113,1),(185,3),(48,10),(218,14),(7,9))
        A = randn(rng,m,k)
        cache = V.ProjectionQR(m,k)
        for data in (A,zeros(m,k),A .* reshape(10.0 .^ range(-10.0,stop=1.0,length=k+1)[2:end],1,k))
            F = V.factor_projection!(cache,data)
            original = copy(data)
            for rhs in (randn(rng,m),randn(rng,m,5),randn(rng,m,2),randn(rng,m))
                saved = copy(rhs)
                @test V.projection_solve(cache,F,rhs) == F \ rhs
                @test rhs == saved
            end
            @test original == data
        end
    end
end

@testset "Projection scratch is local and preserves earlier residuals" begin
    rng = Xoshiro(912)
    X = 1 .+ rand(rng,185,4)
    raw = copy(X)
    y = randn(rng,185)
    a,b,c,d = V.terminal.(1:4)
    h = V.binary(:add,V.affine(:scale,b,-1.3),V.binary(:multiply,c,V.unary(:log,d)))
    t = V.binary(:multiply,V.unary(:cos,a),V.unary(:exp,h))
    terms = [t,V.unary(:sqrt,c),V.unary(:inv,d)]
    z = cos.(X[:,1]) .* exp.(-1.3 .* X[:,2] .+ X[:,3] .* log.(X[:,4]))
    @test V.phenotype(X,t,[-1.3],0) == z
    for weights in (nothing,0.25 .+ X[:,1])
        f = V.fitness_sample(X,y,[1];degree=1,row_scale=weights)
        g = V.fitness_sample(X,y,[1];degree=1,row_scale=weights)
        first_error = V.residual(f,[t],[-1.3])
        saved = copy(first_error)
        for size in (3,1,2,3)
            genes = terms[1:size]
            D = hcat(z,sqrt.(X[:,3]),inv.(X[:,4]))[:,1:size]
            weights === nothing || (D .*= weights)
            D .-= f.Q * (f.Q' * D)
            expected = D * (D \ f.target) - f.target
            actual = V.residual(f,genes,[-1.3])
            @test actual ≈ expected
            @test V.evaluate_child(f,genes).loss ≈ sum(abs2,expected)/length(y)
            @test V.residual(g,genes,[-1.3]) == actual
        end
        other = V.unary(:sin,V.affine(:scale,c,1.4))
        product = V.binary(:multiply,t,other)
        genes = [terms[2],t,product]
        p = [-1.3,-1.3,1.4]
        V.residual(f,genes,p)
        w = V.workspace(f,3)
        p[3] += 0.012
        @test V.perturbed_residual!(w.errors,f,product,p,1,w,view(w.columns,:,3))
        @test w.errors == V.residual(g,genes,p)
        p[1] -= 0.02
        @test V.perturbed_residual!(w.errors,f,t,p,0,w,view(w.columns,:,2))
        @test w.errors == V.residual(g,genes,p)
        pairs = [product,V.binary(:multiply,t,c),V.binary(:multiply,other,c)]
        original = V.gene_columns(X,pairs,[-1.3,1.4,-1.3,1.4])
        original ./= maximum(abs,original;dims=1)
        weights === nothing || (original .*= weights)
        @test V.branch_design(f,pairs) ≈ original - f.Q * (f.Q' * original)
        @test V.workspace(f,1) !== V.workspace(g,1)
        @test V.residual(f,[t,t],[-1.3,-1.3]) === nothing
        @test V.residual(f,[t],[-1.3]) == saved == first_error
        @test X == raw
    end
end

@testset "Damped updates with a large finite Gram matrix" begin
    for scale in (2.0,floatmax(Float64)/2)
        G = reshape([scale],1,1)
        @test only(V.damped_step(G,[scale],V.Diagonal([scale]),10.0)) ≈ 1/11
    end
end

@testset "Branch competition and joint fitting share the training weights" begin
    rng = Xoshiro(6132)
    X = randn(rng,256,2)
    scale = 0.5 .+ abs.(X[:,1])
    y = 1.7 .* sin.(1.45 .* X[:,1]) .+ 0.8 .* X[:,2] .+ 0.03 .* randn(rng,256) ./ scale
    f = V.fitness_sample(X,y,[2];degree=1,row_scale=scale)
    t = V.unary(:sin,V.affine(:scale,V.terminal(1),1.2))
    z = sin.(1.2 .* X[:,1])
    A = hcat(ones(length(y)),X[:,2],z) .* scale
    manual = A * (A \ (y .* scale)) - y .* scale
    @test V.residual(f,[t],[1.2]) ≈ manual
    @test V.branch_design(f,[t])[:,1] ≈ (z .* scale - f.Q * (f.Q' * (z .* scale))) / maximum(abs,z)
    J = V.branch_jacobian(f,[t],[1.2],[1.7])
    @test J[:,1] ≈ 1.7 .* X[:,1] .* cos.(1.2 .* X[:,1]) .* scale
    sub = V.conditional_sample(f,[t])
    @test sub.target ≈ -manual
    @test sub.row_scale === scale
    fit = V.improve_block(f,V.evaluate_child(f,[t]),15)
    @test abs(only(fit.p)-1.45) < 0.01
    @test f.y ≈ y .* scale
    @test f.X === X
end

@testset "Local variation emits physical coordinates without a prediction transform" begin
    rng = Xoshiro(8054)
    X = 2 .* rand(rng,256,3) .- 1
    @test V.variation_coordinates!(copy(X)) === nothing
    raw = (X .+ [1.7 -4.3 0.0]) .* [1e-5 1e4 1.0]
    local_x = copy(raw)
    chart = V.variation_coordinates!(local_x)
    @test maximum(abs,local_x[:,1:2]) <= 1 + eps()
    a = V.unary(:sin,V.affine(:scale,V.terminal(1),2.4))
    b = V.binary(:multiply,V.terminal(2),V.terminal(3))
    h = V.unary(:exp,V.binary(:add,a,V.affine(:phase,b,0.35)))
    shifted = V.unary(:cos,V.affine(:phase,V.terminal(2),0.37))
    @test V.adjustable_origin(a,chart.origin).nparams == a.nparams + 1
    for t in (a,b,h,V.binary(:multiply,a,b),shifted)
        mapped,g = V.physical_gene(t,chart)
        actual = V.phenotype(raw,mapped,V.parameters!(Float64[],mapped),0)
        target = V.phenotype(local_x,t,V.parameters!(Float64[],t),0)
        @test actual .* g ≈ target
        restored = V.local_gene(V.scaled_gene(mapped,g),chart)
        @test V.phenotype(local_x,restored,V.parameters!(Float64[],restored),0) ≈ target
    end
    y = 2.1 .* sin.(2.4 .* local_x[:,1]) .+ 0.7 .* local_x[:,2] .- 1.2
    data = SR.Dataset(permutedims(raw),y)
    opts = SR.Options(;binary_operators=(+,*),unary_operators=(sin,),
        formula_type=:empirical,optimizer_algorithm="LeastSquaresBFGS",save_to_file=false)
    ctx = V.variation_context(data,opts,40,Xoshiro(4))
    child = V.evaluate_child(ctx.pool.sample,ctx.degree == 0 ? [a,V.terminal(2)] : [a])
    tree = V.materialize(ctx,child,data,opts)
    pred,ok = SR.eval_tree_array(tree,data.X,opts)
    @test ok && pred ≈ y
    donors = V.branch_donors!(V.Gene[],V.get_tree(tree),ctx.ops,ctx.coordinates)
    donor = only(donors)
    wave = V.phenotype(ctx.X,donor,V.parameters!(Float64[],donor),0)
    @test ctx.target ≈ 2.1 .* wave .+ 0.7 .* ctx.X[:,2] .- 1.2
    @test V.local_gene(donor,nothing) === donor
    alternative = raw .* [1.0 1.0 3.4]
    V.variation_coordinates!(alternative)
    @test alternative ≈ local_x
    xy = V.binary(:multiply,V.terminal(1),V.terminal(2))
    product_wave = V.unary(:sin,V.affine(:scale,xy,2.0))
    target = sin.(2 .* (local_x[:,1] .- 0.04) .* (local_x[:,2] .+ 0.03))
    sample = V.fitness_sample(local_x,target,1:2;degree=0)
    initial = V.evaluate_child(sample,[product_wave])
    shifted_child = V.refine_origins(sample,initial,chart.origin)
    @test initial.loss > 1e-5
    @test shifted_child.loss < 1e-20
    @test V.adjustable_origin(shifted,chart.origin) === shifted
    projected = V.Offspring(V.Gene[],Float64[],Float64(eps(Float32))^2/2)
    @test V.refine_origins(sample,projected,chart.origin) === projected
end

@testset "Short samples retain relevant inputs and residual degrees of freedom" begin
    rng = Xoshiro(201)
    opts = SR.Options(;binary_operators=(+,*),unary_operators=(sin,cos),
        formula_type=:empirical,optimizer_algorithm="BFGS",save_to_file=false)
    for n in (16,23,24,48,96,127,128)
        X = 2 .* rand(rng,4,n) .- 1
        y = sin.(X[1,:]) .+ X[2,:] .+ X[3,:] .* 0.3 .+ X[4,:] .* 0.02
        data = SR.Dataset(X,y)
        ctx = V.variation_context(data,opts,40,rng)
        @test ctx !== nothing
        f = ctx.pool.sample
        @test size(f.X,1) <= n
        @test 2 * size(f.design,2) <= n
        @test (ctx.branches !== nothing) == (n >= 24)
        @test 12 * V.branch_capacity(n,40) <= n
        if n < 128
            @test length(ctx.pool.leaves) == 4
            genes = [V.unary(:sin,V.terminal(1))]
            if ctx.degree == 0
                append!(genes, V.terminal.(2:4))
            end
            child = V.evaluate_child(f,genes)
            tree = V.materialize(ctx,child,data,opts)
            pred,ok = SR.eval_tree_array(tree,X,opts)
            @test ok && pred ≈ y
        end
    end
    local_x = 0.4 .+ 0.9 .* rand(rng,64,3)
    @test V.variation_coordinates!(copy(local_x)) !== nothing
    unchanged = copy(local_x)
    @test V.variation_coordinates!(unchanged;prefer_native=true) === nothing
    @test unchanged == local_x
    @test V.variation_coordinates!(local_x .* 1e4;prefer_native=true) !== nothing
    @test V.variation_coordinates!(local_x .+ 1e4;prefer_native=true) !== nothing
    @test V.branch_capacity(48,48) == 4
    @test V.branch_capacity(96,48) == 8
    @test V.branch_capacity(512,120) == 20
    tiny = SR.Dataset(randn(rng,2,8),randn(rng,8))
    @test V.variation_context(tiny,opts,32,rng) === nothing
end

@testset "Residual crossover refits an entire set of nonlinear branches" begin
    rng = Xoshiro(9841)
    X = 2 .* rand(rng,5,384) .- 1
    y = 0.1 .+ 0.7 .* X[1,:] .* X[4,:] .+ sin.(2.2 .* X[1,:]) .+
        cos.(1.9 .* X[2,:]) .* X[5,:] .- exp.(0.81 .* X[3,:]) .+
        0.32 .* log.(2.2 .+ X[4,:])
    data = SR.Dataset(X,y)
    opts = SR.Options(;binary_operators=(+,*,/),unary_operators=(sin,cos,exp,log),
        formula_type=:empirical,optimizer_algorithm="BFGS",maxsize=120,save_to_file=false)
    SR.update_baseline_loss!(data,opts)
    ctx = V.variation_context(data,opts,120,rng)
    @test ctx.branches !== nothing
    f = V.fitness_sample(ctx.X,(ctx.target .- ctx.center) ./ ctx.scale,1:5)
    a,b,c,d,e = V.terminal.(1:5)
    genes = [V.unary(:sin,V.affine(:scale,a,2.5)),
        V.binary(:multiply,V.unary(:cos,V.affine(:scale,b,1.6)),e),
        V.unary(:exp,V.affine(:scale,c,1.0)),V.unary(:log,V.affine(:phase,d,2.5))]
    initial = V.evaluate_child(f,genes)
    refined = V.improve_block(f,initial,30)
    @test refined.loss < 1e-22
    @test initial.loss > 1e-9
    pool = V.mating_pool(f,1:5,ctx.pool.ops,[a,b,c,d,e],120)
    tree = V.materialize(merge(ctx,(;pool)),refined,data,opts;prune=true)
    pred,ok = SR.eval_tree_array(tree,X,opts)
    @test ok && pred ≈ y
    parent = SR.PopMember(data,tree,opts;deterministic=true)
    original = copy(parent.tree)
    donors = V.branch_donors!(V.Gene[],V.get_tree(tree),ctx.ops)
    @test length(donors) == 4
    sub = V.conditional_sample(f,V.inherit_child(refined)[[1,3,4]])
    repaired = V.factor_exchange(rng,pool,sub,genes[2].a,[a,b,c,d,e])
    @test repaired !== nothing
    @test V.evaluate_child(sub,[repaired]).loss < 1e-14
    @test V.single_input(first(genes),a)
    @test !V.single_input(genes[2],b)
    @test V.marginal_branches(f,pool.leaves,V.branch_population(rng,pool,donors)) !== nothing
    child, work = V.semantic_variation!(ctx,parent,data,opts,rng)
    @test child !== nothing && work > 0
    @test ctx.branches.visits == 1 && isfinite(ctx.branches.loss)
    retained = ctx.branches.loss
    for i in 2:5
        V.semantic_variation!(ctx,parent,data,opts,rng)
    end
    @test ctx.branches.visits == 5 && ctx.branches.loss <= retained
    @test isequal(parent.tree,original)
    compact = V.variation_context(data,opts,32,rng)
    @test compact.branches !== nothing
    _, work = V.semantic_variation!(compact,parent,data,opts,rng)
    @test compact.branches.visits == 1 && work > 0
    @test V.variation_context(data,opts,23,rng).branches === nothing
end

@testset "Branch exchange accounts for movement of retained constants" begin
    rng = Xoshiro(301)
    X = 2 .* rand(rng,256,3) .- 1
    x,y,z = eachcol(X)
    a,b,c = V.terminal.(1:3)
    parent = V.unary(:sin,V.affine(:scale,a,2.0))
    target = sin.(2.01 .* x) .+ 0.0002 .* y .* z
    f = V.fitness_sample(X,target,1:3;degree=0)
    fixed = V.conditional_sample(f,[parent])
    moving = V.conditional_sample(f,[parent];tangent=true)
    @test size(moving.Q,2) == size(fixed.Q,2) + 1
    @test sum(abs2,moving.target) < 0.01 * sum(abs2,fixed.target)
    derivative = x .* cos.(2 .* x)
    @test abs(sum(moving.target .* derivative)) < 1e-10
    candidates = [V.binary(:multiply,a,V.unary(:cos,V.affine(:scale,a,2.0))),
                  V.binary(:multiply,b,c)]
    term = V.branch_tournament(f,candidates,V.branch_design(f,candidates),moving,0.0)
    @test term === last(candidates)
    fit = V.improve_block(f,V.evaluate_child(f,[parent,term]),12)
    @test fit.loss < 1e-22
    @test only(fit.p) ≈ 2.01
    @test parent.a.value == 2.0
end

@testset "Sparse exchange separates a weak nonlinear branch from a strong signal" begin
    rng = Xoshiro(517)
    X = 2 .* rand(rng,384,3) .- 1
    x,y,z = eachcol(X)
    a,b,c = V.terminal.(1:3)
    target = 3 .* x .+ 0.2 .* cos.(2.4 .* z) .+ 0.01 .* randn(rng,length(x))
    f = V.fitness_sample(X,target,1:3;degree=0)
    candidates = [a,b,c,V.binary(:multiply,c,c),V.unary(:cos,V.affine(:scale,c,1.0))]
    D = V.branch_design(f,candidates)
    term = V.sparse_exchange(f,[a],candidates,D,30,1e-4)
    @test term.op === :cos
    @test term.a.value ≈ 2.4 atol=0.15
    @test V.sparse_exchange(f,[a,term],candidates,D,30,1e-3) === nothing
    pool = V.mating_pool(f,1:3,[:sin,:cos,:exp],[a,b,c],36)
    child = V.sparse_branches(rng,pool,[term],1e-4)
    @test child.loss < 1.5e-4
    @test sum(t -> t.nodes+3,child.genes) <= pool.maxsize
    @test f.calls[] > length(candidates)
end

@testset "Collinear branches can enter together on a single input" begin
    rng = Xoshiro(391)
    X = 2 .* rand(rng,272,1) .- 1
    x = X[:,1]
    y = 1.5 .* sin.(2.7 .* x) .- 0.9 .* x
    dataset = SR.Dataset(Matrix(X'),y)
    opts = SR.Options(;binary_operators=(+,*),unary_operators=(sin,exp),
        formula_type=:empirical,optimizer_algorithm="LeastSquaresBFGS",
        save_to_file=false,maxsize=36)
    ctx = V.variation_context(dataset,opts,opts.maxsize,rng)
    @test ctx.branches !== nothing
    a = V.terminal(1)
    terms = [a,V.unary(:sin,V.affine(:scale,a,2.0)),V.binary(:multiply,a,a)]
    f = V.fitness_sample(X,y .- 0.3,[1];degree=0)
    child = V.paired_start(f,terms,36,1e-5)
    @test child.loss < 1e-20
    @test V.paired_start(f,terms,6,1e-5) === nothing
    @test V.refit_without_intercept(f,child,y,1e-5).loss < 1e-20
    @test V.refit_without_intercept(f,child,y .+ 1.0,1e-5) === child
    @test V.paired_start(f,[a,a],36,1e-5) === nothing
end

@testset "Automatic batching retains an independent mutation sample" begin
    rng = Xoshiro(492)
    X = 2 .* rand(rng,4,1200) .- 1
    y = X[1,:] .* X[2,:] .+ cos.(X[3,:]) .+ X[4,:]
    data = SR.Dataset(X,y)
    function settings(mode)
        return SR.Options(;binary_operators=(+,*),unary_operators=(sin,cos),
            formula_type=:empirical,optimizer_algorithm="BFGS",maxsize=96,
            batching=mode,save_to_file=false)
    end
    opts = settings(:auto)
    sub = SR.SingleIterationModule._iteration_dataset(data,opts,rng)
    @test sub.n < data.n
    sample = SR.SingleIterationModule._proposal_dataset(data,sub,opts)
    @test SR.SingleIterationModule._proposal_dataset(sub,sub,opts) === sub
    @test SR.SingleIterationModule._proposal_dataset(data,sub,settings(true)) === sub
    ctx = V.variation_context(sample,opts,96,rng)
    @test ctx.nrows == data.n
    @test length(ctx.target) == 512
    @test ctx.branches !== nothing
    @test V.variation_context(sub,settings(true),96,rng) === nothing
end
@testset "Correlated branches can recombine into a single product" begin
    rng = Xoshiro(227)
    X = 2 .* rand(rng,216,2) .- 1
    a,b = V.terminal.(1:2)
    t = V.binary(:multiply,a,V.unary(:exp,V.affine(:scale,b,0.51)))
    y = X[:,1] ./ (1.82 .+ X[:,2].^2)
    f = V.fitness_sample(X,y,1:2;degree=0)
    pool = V.mating_pool(f,1:2,[:inv],V.Gene[],24)
    child = V.evaluate_child(f,[t,a])
    merged = V.merge_products(pool,child,V.factor_atoms(rng,pool),1e-6)
    @test length(merged.genes) == 1
    @test merged.loss < 1e-18
    @test child.genes == [t,a]
end

@testset "A change of basis can dispense with the fitted offset" begin
    rng = Xoshiro(852)
    X = 2 .* rand(rng,224,2) .- 1
    a,b = V.terminal.(1:2)
    y = 0.91 .* exp.(-0.37 .* X[:,1]) .+ 1.13 .* X[:,2]
    f = V.fitness_sample(X,y .- sum(y)/length(y),1:2;degree=0)
    pool = V.mating_pool(f,1:2,[:exp,:sqrt],V.Gene[],30)
    root = V.unary(:sqrt,V.affine(:phase,a,1.6))
    child = V.improve_block(f,V.evaluate_child(f,[root,b]),12)
    best = V.refit_without_intercept(f,child,y,1e-6,pool,rng)
    @test best.loss < 1e-18
    @test first(best.genes).op == :exp
    @test first(child.genes).op == :sqrt
end

@testset "Shared factors survive coefficient fitting and compact decoding" begin
    a,b,c = V.terminal.(1:3)
    f = V.unary(:sin,V.affine(:scale,a,1.7))
    t = V.binary(:multiply,f,b)
    v = V.binary(:multiply,c,V.unary(:sin,V.affine(:scale,a,nextfloat(1.7))))
    terms = [t,v,a]
    weights = [0.72,nextfloat(0.72),-1.1]
    V.factor_sum!(terms,weights)
    @test weights == [0.72,-1.1]
    @test terms == [V.binary(:multiply,f,V.binary(:add,b,c)),a]
    @test V.combine_products(f,1.0,b,1.0) === nothing
    @test V.combine_products(t,2.0,t,-2.0)[2] == 0.0
    opts = SR.Options(;binary_operators=(+,*,/),unary_operators=(sin,),
        formula_type=:empirical,save_to_file=false)
    ops = V.operator_indices(opts)
    X = 1 .+ rand(Xoshiro(122),3,136)
    for (p,q) in ((t,v),(t,f),(f,v),(t,t))
        u,g = V.combine_products(p,-0.87,q,0.51)
        tree = V.compact_product(u,g,ops,SR.Node,Float64)
        y,ok = SR.eval_tree_array(tree,X,opts)
        @test ok
        @test y ≈ sin.(1.7 .* X[1,:]) .* (-0.87 .* (p === t ? X[2,:] : 1.0) .+
            0.51 .* (q === t ? X[2,:] : q === v ? X[3,:] : 1.0))
    end
    denom = V.unary(:inv,c)
    ratio = V.compact_product(V.binary(:multiply,denom,a),1.0,ops,SR.Node,Float64)
    @test ratio.op == ops.inv
    @test V.get_child(ratio,1).degree == 0
    @test first(SR.eval_tree_array(ratio,X,opts)) ≈ X[1,:] ./ X[3,:]
end

@testset "Interaction projection keeps independent main effects" begin
    X = 2 .* rand(Xoshiro(994),288,3) .- 1
    x,y,z = eachcol(X)
    a,b,c = V.terminal.(1:3)
    target = 1.1 .* sin.(1.3 .* x .- 1.5 .* y .+ 0.7) .+ 0.6 .* exp.(0.49 .* z)
    f = V.fitness_sample(X,target,1:3;degree=0)
    pool = V.mating_pool(f,1:3,[:sin,:cos,:exp],V.Gene[],44)
    profile = V.residual_basis(f,[hcat(x,x,y,z)])
    @test size(profile.Q,2) == 4
    @test maximum(abs,profile.Q' * profile.target) < 1e-10
    @test V.contains_input(V.binary(:add,a,b),b)
    @test !V.contains_input(V.binary(:add,a,b),c)
    trials = [V.partial_branches(Xoshiro(i),pool) for i in 1:8]
    @test any(t -> t !== nothing && t.loss < 1e-14,trials)
    @test f.calls[] > 8
    flat = V.fitness_sample(X,x.^2 .+ y,1:3;degree=0)
    flatpool = V.mating_pool(flat,1:3,[:exp],V.Gene[],40)
    @test V.partial_branches(Xoshiro(2),flatpool) === nothing
end

@testset "Projected powers respect policy, precision and parent ownership" begin
    for T in (Float32,Float64)
        rng = Xoshiro(31)
        X = T(0.5) .+ rand(rng,T,2,128)
        y = T(1.3) .* (X[1,:] .+ T(0.45)) .^ T(-3/2) .+ X[2,:]
        data = SR.Dataset(X,y)
        opts = SR.Options(;binary_operators=(+,*,^),exponent_mode=:fractional,
            exponent_range=(-1.5,-1.5),exponent_max_denominator=2,
            formula_type=:empirical, optimizer_algorithm="LeastSquaresBFGS", deterministic=true,
            maxsize=32,save_to_file=false,input_stream=devnull)
        SR.update_baseline_loss!(data,opts)
        ctx = V.variation_context(data,opts,32,rng)
        @test ctx !== nothing
        x = V.terminal(1)
        unlocked = V.affine(:power,V.affine(:phase,x,0.45),-1.48)
        locked = V.lock_powers(unlocked,T[-1.5])
        @test locked.value == -1.5 && locked.nparams == 1
        @test unlocked.nparams == 2
        gene = V.decode_subtree(locked,ctx.ops,SR.Node,T)
        @test SR.CoreModule.ExponentPolicyModule.check_exponents(gene,opts)
        parent = SR.PopMember(data,SR.create_expression(gene,opts,data),opts;deterministic=true)
        original = copy(parent.tree)
        child, work = V.semantic_variation!(ctx,parent,data,opts,rng)
        @test work > 0
        @test child !== nothing
        @test SR.CoreModule.ExponentPolicyModule.check_exponents(child,opts)
        @test isequal(parent.tree,original)
        yhat, valid = SR.eval_tree_array(child,X,opts)
        @test valid
        @test maximum(abs,yhat-y) < 1e-4
    end
end

@testset "Integer exponents on signed inputs remain fixed during joint refinement" begin
    x = collect(range(-1.2,1.2;length=96))
    X = hcat(x)
    y = x.^5 .+ 0.45 .* cos.(x)
    f = V.fitness_sample(X,y,[1];degree=0)
    pool = V.mating_pool(f,[1],[:sin,:cos],[V.terminal(1)],36)
    values = collect(2.0:6.0)
    fitted = V.power_trial(Xoshiro(732),pool,values)
    @test fitted !== nothing
    @test fitted.loss < 1e-18
    terms = V.signed_powers!(V.Gene[],V.terminal(1),values)
    @test length(terms) == 5
    @test all(t -> t.op === :fixed_power && t.nparams == 1,terms)
    @test all(t -> V.lock_powers(t,values) === t,terms)
    @test isempty(V.signed_powers!(V.Gene[],V.terminal(1),[0.5,1.5]))
end

@testset "Mating pool retains different shapes and improves coefficients in place" begin
    x,y = V.terminal(1),V.terminal(2)
    a = V.binary(:multiply,V.unary(:sin,V.affine(:scale,x,1.0)),y)
    b = V.binary(:multiply,y,V.unary(:sin,V.affine(:scale,x,2.0)))
    c = V.binary(:multiply,y,V.unary(:cos,V.affine(:scale,x,1.0)))
    @test V.branch_shape(a) == V.branch_shape(b) != V.branch_shape(c)
    elite = V.Offspring[]
    for (t,loss) in ((a,0.3),(c,0.4),(b,0.1),(a,0.2))
        V.retain_elite!(elite,V.Offspring([t],[t === b ? 2.0 : 1.0],loss))
    end
    @test [child.loss for child in elite] == [0.1,0.4]
    @test first(elite).p == [2.0]
    for i in 1:30
        V.retain_elite!(elite,V.Offspring([V.terminal(i)],Float64[],1.0/i))
    end
    @test length(elite) == 16
    @test issorted(elite;by=t->t.loss)
end

@testset "Population crossover explores complementary variable groups" begin
    rng = Xoshiro(987)
    X = 2rand(rng,4,240) .- 1
    y = 1.3 .* sin.(7.8 .* X[1,:] .- 0.86 .* X[3,:] .+ 0.12) .+
        cos.(5.4 .* (X[2,:] .+ 0.04) .* X[4,:]) .+ 0.11 .* X[1,:]
    data = SR.Dataset(X,y)
    opts = SR.Options(;binary_operators=(+,*,/),unary_operators=(sin,cos,exp,sqrt,log),
        maxsize=60,optimizer_algorithm="LeastSquaresBFGS",formula_type=:empirical,
        deterministic=true,save_to_file=false,input_stream=devnull)
    SR.update_baseline_loss!(data,opts)
    source = SR.Node(;op=1,l=SR.Node(Float64;feature=1))
    parent = SR.PopMember(data,SR.create_expression(source,opts,data),opts;deterministic=true)
    original = copy(parent.tree)
    population = (;members=[parent,copy(parent)])
    best = Inf
    roles = Int[]
    for island in 1:11
        ctx = V.variation_context(data,opts,60,rng;island,population)
        push!(roles,ctx.arity)
        @test length(V.diverse_donors(population,ctx.ops,ctx.coordinates)) == 1
        ctx.arity == 0 && continue
        child,work = V.diverse_crossover(ctx,data,opts,rng)
        @test work > 0
        child === nothing && continue
        pred,valid = SR.eval_tree_array(child,X,opts)
        valid && (best=min(best,maximum(abs,pred-y)))
    end
    @test Set(roles) == Set((0,2,3,4))
    @test count(iszero,roles) > length(roles) ÷ 2
    @test best < 1e-5
    @test isequal(parent.tree,original)
end

@testset "Component crossover restores marginal terms alongside interactions" begin
    rng = Xoshiro(148)
    X = 2rand(rng,4,384) .- 1
    y = 0.8 .+ sin.(1.7 .* X[1,:] .- 1.3 .* X[4,:]) .+
        2 .* exp.(0.33 .* X[2,:]) ./ (1.2 .+ X[3,:].^2) .+ 0.72 .* X[4,:]
    data = SR.Dataset(X,y)
    opts = SR.Options(;binary_operators=(+,*,/),unary_operators=(sin,cos,exp),
        maxsize=112,optimizer_algorithm="LeastSquaresBFGS",formula_type=:empirical,
        deterministic=true,save_to_file=false,input_stream=devnull)
    SR.update_baseline_loss!(data,opts)
    source = SR.Node(;op=1,l=SR.Node(Float64;feature=1))
    parent = SR.PopMember(data,SR.create_expression(source,opts,data),opts;deterministic=true)
    original = copy(parent.tree)
    ctx = V.variation_context(data,opts,112,rng;island=1,population=(;members=[parent]))
    ctx.branches.visits = 6
    child,work = V.semantic_variation!(ctx,parent,data,opts,rng)
    @test work > 0
    @test child !== nothing
    @test SR.compute_complexity(child,opts) <= 112
    pred,valid = SR.eval_tree_array(child,X,opts)
    @test valid
    @test maximum(abs,pred-y) < 1e-4
    @test isequal(parent.tree,original)
    @test ctx.branches.visits == 7
    @test !isempty(ctx.branches.genes)
    @test ctx.branches.loss < 1e-8
end

@testset "Correlated components can be replaced by a single fitted branch" begin
    X = 2rand(Xoshiro(662),320,2) .- 1
    y = exp.(0.67 .* X[:,1])
    f = V.fitness_sample(X,y,[1,2];degree=0)
    x = V.terminal(1)
    pool = V.mating_pool(f,[1,2],[:exp],V.Gene[x],96)
    genes = [V.unary(:exp,V.affine(:scale,x,a)) for a in (0.5,0.83)]
    original = V.evaluate_child(f,genes)
    merged = V.combine_components(pool,original,genes,V.Gene[],V.Gene[x])
    @test length(merged) == 1
    @test V.evaluate_child(f,merged).loss < 1e-15
    @test length(original.genes) == 2
end

@testset "A nonlinear link can inherit two interacting subtrees" begin
    rng = Xoshiro(808)
    X = 2rand(rng,3,384) .- 1
    y = 0.3 .+ 1.9 .* sin.(1.3 .* (X[1,:] .* X[2,:] .+ X[3,:]))
    data = SR.Dataset(X,y)
    opts = SR.Options(;binary_operators=(+,*),unary_operators=(sin,),
        maxsize=64,optimizer_algorithm="LeastSquaresBFGS",formula_type=:empirical,
        deterministic=true,save_to_file=false,input_stream=devnull)
    SR.update_baseline_loss!(data,opts)
    source = SR.Node(;op=2,l=SR.Node(Float64;feature=1),r=SR.Node(Float64;feature=2))
    parent = SR.PopMember(data,SR.create_expression(source,opts,data),opts;deterministic=true)
    original = copy(parent.tree)
    ctx = V.variation_context(data,opts,64,rng;island=3,population=(;members=[parent]))
    ctx.branches.visits = 10
    child,work = V.semantic_variation!(ctx,parent,data,opts,rng)
    @test child !== nothing && work > 0
    @test isequal(parent.tree,original)
    @test SR.compute_complexity(child,opts) <= 64
    predicted,complete = SR.eval_tree_array(child,X,opts)
    @test complete && maximum(abs,predicted-y) < 1e-5
    @test ctx.branches.visits == 11 && ctx.branches.loss < 1e-10
    @test !isempty(ctx.branches.genes)
end

end
