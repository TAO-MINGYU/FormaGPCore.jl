using Documenter
using DocumenterVitepress
using SymbolicUtils
using FormaGPCore.SymbolicRegression
using FormaGPCore.SymbolicRegression:
    AbstractExpression,
    ExpressionInterface,
    Dataset,
    update_baseline_loss!,
    AbstractOptions,
    mutate!,
    condition_mutation_weights!,
    sample_mutation,
    MutationResult,
    AbstractRuntimeOptions,
    AbstractSearchState,
    @extend_operators,
    AbstractPlugin,
    MutationEvent,
    init_plugin_state,
    init_plugin_states,
    fork_plugin_state,
    refresh_worker_plugin_state,
    on_search_start!,
    on_search_end!,
    on_generation_end!,
    on_cycle_start!,
    on_cycle_end!,
    on_mutation_end!,
    init_member,
    tournament_cost_multiplier,
    mutation_acceptance_multiplier,
    prepare_mutation_context,
    condition_mutation!,
    AdaptiveMutationWeightsPlugin,
    SimulatedAnnealingPlugin,
    MutationBurstPlugin
using DynamicExpressions

include("utils.jl")
process_literate_blocks("test")
process_literate_blocks("examples")
archived_example = joinpath(@__DIR__, "..", "upstream_test", "integration", "ext", "mlj",
                            "parametric_search", "test_parametric_template_search.jl")
for (output_file, content) in match_literate_blocks(read(archived_example, String))
    content = replace(content, "using SymbolicRegression" => "using FormaGPCore.SymbolicRegression")
    process_literate_block(output_file, content, archived_example)
end

proper_yaml = """```@raw html
---
layout: home

hero:
  name: FormaGPCore.jl
  text: Discover Mathematical Laws from Data
  tagline: Fast, flexible evolutionary algorithms for interpretable machine learning
  actions:
    - theme: brand
      text: Get Started
      link: /examples
    - theme: alt
      text: API Reference 📚
      link: /api
    - theme: alt
      text: View on GitHub
      link: https://github.com/TAO-MINGYU/FormaGPCore.jl
  image:
    src: /logo.png
    alt: FormaGPCore.jl

features:
  - icon: 🔬
    title: Interpretable By Design
    details: Discovers interpretable mathematical expressions instead of black-box models.

  - icon: 🚀
    title: Parallel search
    details: Run evolutionary populations across Julia threads or worker processes.

  - icon: 🔧
    title: Extremely Customizable
    details: "Customize everything: operators, loss functions, complexity, input types, optimizer, and more."

  - icon: 🔌
    title: Julia Native
    details: Built for automatic interoperability with the entire scientific computing stack.
---
```

"""

function post_process_vitepress_index()
    is_production = get(ENV, "DOCUMENTER_PRODUCTION", "false") == "true"
    build_subdir = is_production ? "1" : "."

    for index_path in [
        joinpath(@__DIR__, "build", ".documenter", "index.md"),
        joinpath(@__DIR__, "build", build_subdir, "index.md"),
    ]
        process_single_index_file(index_path)
    end
end

function process_single_index_file(index_path)
    if !isfile(index_path)
        @warn "Index file not found: $index_path - skipping"
        return false
    end

    content = read(index_path, String)

    has_hero_pattern = occursin(r"hero:\s*name:", content)
    if has_hero_pattern
        content = replace(content, r"^.*?(?=## Example)"s => proper_yaml)
    end

    content = replace(content, "&lt;" => "<")
    content = replace(content, "&gt;" => ">")
    content = replace(content, "&quot;" => "\"")
    content = replace(content, "&#39;" => "'")
    content = replace(content, "&amp;" => "&")

    write(index_path, content)
    return true
end

readme = open(dirname(@__FILE__) * "/../README.md") do io
    read(io, String)
end

vitepress_frontmatter = proper_yaml

readme = replace(readme, r"<!--.*?-->" => s"")
readme = replace(readme, r"<[/]?div.*" => s"")
readme = replace(readme, r"\*\*Contents\*\*:.*?(?=## )"s => s"")
readme = replace(readme, r"## Contributors ✨.*$"s => s"")
readme = replace(
    readme,
    r"https://github.com/MilesCranmer/SymbolicRegression.jl/assets/7593028/f5b68f1f-9830-497f-a197-6ae332c94ee0" => """```@raw html
<div align="center">
<video width="800" height="600" controls>
<source src="https://github.com/MilesCranmer/SymbolicRegression.jl/assets/7593028/f5b68f1f-9830-497f-a197-6ae332c94ee0" type="video/mp4">
</video>
</div>
```""",
)

readme = replace(readme, r"(<table>.*?</table>)"s => s"```@raw html\n\1\n```")

readme = vitepress_frontmatter * readme

index_base = open(dirname(@__FILE__) * "/src/index_base.md") do io
    read(io, String)
end

index_md_path = dirname(@__FILE__) * "/src/index.md"
open(index_md_path, "w") do io
    write(io, readme)
    write(io, "\n")
    write(io, index_base)
end

function preprocess_source_index()
    index_path = joinpath(@__DIR__, "src", "index.md")
    if !isfile(index_path)
        @warn "Source index file not found: $index_path - skipping"
        return false
    end

    content = read(index_path, String)

    has_hero_pattern = occursin(r"hero:\s*name:", content)
    if has_hero_pattern
        content = replace(content, r"^.*?(?=## Example)"s => proper_yaml)
    end

    content = replace(content, "&lt;" => "<")
    content = replace(content, "&gt;" => ">")
    content = replace(content, "&quot;" => "\"")
    content = replace(content, "&#39;" => "'")
    content = replace(content, "&amp;" => "&")

    write(index_path, content)
    return true
end

function generate_favicons()
    logo_path = joinpath(@__DIR__, "src", "assets", "logo.png")
    public_dir = joinpath(@__DIR__, "src", "public")

    if !isfile(logo_path)
        @warn "Logo file not found at: $logo_path - skipping favicon generation"
        return false
    end

    mkpath(public_dir)

    @info "Generating favicon files from logo.png..."

    cp(logo_path, joinpath(public_dir, "logo.png"); force=true)

    favicon_configs = [
        ("favicon.ico", "32x32"),
        ("favicon-16x16.png", "16x16"),
        ("favicon-32x32.png", "32x32"),
        ("apple-touch-icon.png", "180x180"),
    ]

    for (filename, size) in favicon_configs
        output_path = joinpath(public_dir, filename)
        magick_cmd = Sys.which("magick") !== nothing ? "magick" : "convert"
        run(`$(magick_cmd) $(logo_path) -resize $(size) -background none -gravity center -extent $(size) $(output_path)`)
        @info "Generated: $filename"
    end

    return true
end

preprocess_source_index()

generate_favicons()

const docs_repo = "github.com/TAO-MINGYU/FormaGPCore.jl"
deploy_decision = Documenter.deploy_folder(
    Documenter.auto_detect_deploy_system();
    repo=docs_repo,
    devbranch="main",
    devurl="dev",
    push_preview=true,
)

current_version = let
    version = get(ENV, "DOCUMENTER_VERSION", nothing)
    if version !== nothing && !isempty(version)
        version
    else
        fallback = get(ENV, "DOCUMENTER_CURRENT_VERSION", nothing)
        if fallback !== nothing && !isempty(fallback)
            fallback
        else
            "dev"
        end
    end
end

DocMeta.setdocmeta!(
    SymbolicRegression,
    :DocTestSetup,
    :(using LossFunctions, DynamicExpressions);
    recursive=true,
)

makedocs(;
    sitename="FormaGPCore.jl",
    authors="Mingyu Tao, Miles Cranmer, and contributors",
    version=current_version,
    doctest=true,
    clean=get(ENV, "DOCUMENTER_PRODUCTION", "false") == "true",
    warnonly=[:docs_block, :cross_references, :missing_docs],
    format=DocumenterVitepress.MarkdownVitepress(;
        repo=docs_repo,
        devbranch="main",
        devurl="dev",
        deploy_url=nothing,
        deploy_decision,
        build_vitepress=get(ENV, "DOCUMENTER_PRODUCTION", "false") == "true",
        md_output_path=if get(ENV, "DOCUMENTER_PRODUCTION", "false") == "true"
            ".documenter"
        else
            "."
        end,
    ),
    pages=[
        "Home" => "index.md",
        "Examples" => [
            "Short Examples" => "examples.md",
            "Template Expressions" => "examples/template_expression.md",
            "Parameterized Expressions" => "examples/parameterized_function.md",
            "Parameterized Template Expressions" => "examples/template_parametric_expression.md",
            "Custom Types" => "examples/custom_types.md",
            "Writing a Custom Plugin" => "examples/plugin_tutorial.md",
            "Using FormaGPCore.jl on a Cluster" => "slurm.md",
        ],
        "API" => "api.md",
        "Losses" => "losses.md",
        "Types" => "types.md",
        "Customization" => "customization.md",
        "Plugins" => "plugins.md",
    ],
)

post_process_vitepress_index()

function fix_empty_bases()
    bases_file = joinpath(@__DIR__, "build", "bases.txt")
    mkpath(dirname(bases_file))

    if !isfile(bases_file)
        @info "Creating bases.txt for dev deployment"
        write(bases_file, "dev\n")
    else
        bases = filter(!isempty, readlines(bases_file))
        if isempty(bases)
            @info "Fixing empty bases.txt for dev deployment"
            write(bases_file, "dev\n")
        else
            @info "bases.txt already exists with $(length(bases)) bases: $bases"
        end
    end
end

fix_empty_bases()

function fix_vitepress_production_output()
    build_index_html = joinpath(@__DIR__, "build", "1", "index.html")
    if !isfile(build_index_html)
        @warn "Production index.html not found: $build_index_html"
        return false
    end

    content = read(build_index_html, String)

    if occursin(r"<p>layout: home</p>", content)
        @info "Detected literal YAML frontmatter in production HTML - fixing..."

        content = replace(
            content,
            r"<div><hr><p>layout: home</p>.*?<hr>" => """<div class="VPDoc">
                                                      <div class="vp-doc">
                                                      <h1>FormaGPCore.jl</h1>
                                                      <p><strong>Note:</strong> VitePress home layout not working in production mode. Please use the dev server or check the documentation.</p>
                                                      </div>
                                                      </div>""";
            count=1,
        )

        write(build_index_html, content)
        @info "Applied temporary fix to production HTML output"
        return true
    end

    return false
end

fix_vitepress_production_output()

DocumenterVitepress.deploydocs(; repo=docs_repo, target="build", devbranch="main")
