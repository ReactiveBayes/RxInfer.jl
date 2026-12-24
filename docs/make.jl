using RxInfer
using Documenter
using DocumenterMermaid
using DocumenterInterLinks, DocInventories
using Dates

# A registered package's site, by its published inventory. A first request to GitHub Pages can take
# seconds, longer than DocInventories' default timeout of one second, so it waits longer.
registered(name) = Inventory(
    "https://reactivebayes.github.io/$(name).jl/stable/objects.inv";
    root_url = "https://reactivebayes.github.io/$(name).jl/stable/", timeout = 30,
)

# The ReactiveMP ecosystem's sites, for `@extref` links, each by its published inventory.
const REGISTERED_SITES = [
    "ReactiveMP", "MessagePassingRulesBase", "MessagePassingRulesApproximations", "StandardMessagePassingRules",
    "DeltaMessagePassingRules", "GaussianCouplingMessagePassingRules", "SoftDotMessagePassingRules",
    "AutoregressiveMessagePassingRules", "ContinuousTransitionMessagePassingRules",
    "PolyaMessagePassingRules", "BIFMMessagePassingRules", "FlowMessagePassingRules",
    "DiscreteTransitionMessagePassingRules", "GCVMessagePassingRules",
]
links = InterLinks(
    (name => registered(name) for name in REGISTERED_SITES)...,
)

## https://discourse.julialang.org/t/generation-of-documentation-fails-qt-qpa-xcb-could-not-connect-to-display/60988
## https://gr-framework.org/workstations.html#no-output
ENV["GKSwstype"] = "100"

DocMeta.setdocmeta!(RxInfer, :DocTestSetup, :(using RxInfer); recursive=true)

draft = get(ENV, "DOCS_DRAFT", "false") == "true"

makedocs(;
    draft=draft,
    warnonly=draft,
    # External links are checked too; these publishers answer scripted requests with 403, and
    # LinkedIn with 429. TU/e's research portal answers them with a Cloudflare challenge (403).
    linkcheck=!draft,
    linkcheck_ignore=[r"doi\.org/", r"mdpi\.com/", r"dl\.acm\.org/", r"ieeexplore\.ieee\.org/", r"linkedin\.com/", r"research\.tue\.nl/"],
    modules=[RxInfer],
    authors="Bagaev Dmitry <d.v.bagaev@tue.nl> and contributors",
    sitename="RxInfer.jl",
    plugins=[links],
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://docs.rxinfer.com/stable",
        edit_link="main",
        warn_outdated=true,
        # Documenter replaces an interactive picture larger than this (8 KiB by default) with an image
        example_size_threshold=200 * 1024,
        size_threshold_warn=500 * 1024,
        size_threshold=1000 * 1024,
        sidebar_sitename=false,
        assets=["assets/theme.css", "assets/header.css", "assets/header.js", "assets/chat.js", "assets/favicon.ico"],
        analytics="G-X4PH160GMF",
        description="Julia package for automated Bayesian inference on a factor graph with reactive message passing",
        footer="Created in [BIASlab](https://biaslab.github.io/), maintained by [ReactiveBayes](https://github.com/ReactiveBayes), powered by [Documenter.jl](https://github.com/JuliaDocs/Documenter.jl) and the [Julia Programming Language](https://julialang.org/)."
    ),
    pages=[
        "Home" => "index.md",
        "Concepts" => [
            "concepts/probability-distributions.md",
            "concepts/bayesian-inference.md",
            "concepts/factor-graphs.md",
            "concepts/message-passing.md",
            "concepts/variational-inference.md",
            "concepts/constraints-specification.md",
            "concepts/reactive-programming.md",
        ],
        "User guide" => [
            "Getting started" => "manuals/getting-started.md",
            "RxInfer.jl vs. Others" => "manuals/comparison.md",
            "Model specification" => "manuals/model-specification.md",
            "Variational inference" => [
                "Bethe Free Energy" => "manuals/variational/bethe-free-energy.md",
                "Constraints specification" => "manuals/variational/constraints-specification.md",
                "Functional form constraints" => "manuals/variational/functional-forms.md"
            ],
            "Message passing by hand" => [
                "Messages by hand" => "manuals/learning/messages-by-hand.md",
                "Variational message passing by hand" => "manuals/learning/vmp-by-hand.md",
            ],
            "Understanding Rules" => "manuals/rules_and_nodes.md",
            "Inference specification" => [
                "Overview" => "manuals/inference/overview.md",
                "Static inference" => "manuals/inference/static.md",
                "Streamline inference" => "manuals/inference/streamlined.md",
                "Static vs. Streamlined" => "manuals/inference/static-vs-streamlined.md",
                "Initialization" => "manuals/inference/initialization.md",
                "Check a model before inference" => "manuals/inference/check.md",
                "Algorithm specification" => "manuals/inference/algorithm-specification.md",
                "Auto-updates" => "manuals/inference/autoupdates.md",
                "Partially-referenced (sparse) data" =>
                    "manuals/inference/partial-data.md",
                "Callbacks" => "manuals/inference/callbacks.md",
                "Benchmark callbacks" => "manuals/inference/benchmark-callbacks.md",
                "Trace callbacks" => "manuals/inference/trace-callbacks.md",
                "Early stopping" => "manuals/inference/early-stopping.md",
                "Deterministic nodes" => "manuals/inference/delta-node.md",
                "Non-conjugate inference" => "manuals/inference/nonconjugate.md",
                "Undefined message update rules" => "manuals/inference/undefinedrules.md",
                "The inference report" => "manuals/inference/report.md",
                "Inference results postprocessing" => "manuals/inference/postprocess.md",
                "Creating your own custom nodes" => "manuals/inference/create-node.md",
            ],
            "Performance Tips" => "manuals/performance-tips.md",
            "FAQ" => "manuals/faq.md",
            "Debugging" => "manuals/debugging.md",
            "Session summary" => "manuals/session_summary.md",
            "Sharing sessions & telemetry" => "manuals/telemetry.md",
            "Migration guides" => [
                "Migration from v5 to v6" => "manuals/migration/v5-to-v6.md",
                "Migration from v2 to v3" => "manuals/migration/v2-to-v3.md",
                "Migration from v4 to v5" => "manuals/migration/v4-to-v5.md",
            ],
            "Sharp bits of RxInfer" => [
                "Overview" => "manuals/sharpbits/overview.md",
                "Rule Not Found Error" => "manuals/sharpbits/rule-not-found.md",
                "A prior that does not fit its likelihood" => "manuals/sharpbits/non-conjugate-prior.md",
                "Unknown variables that need a factorization" => "manuals/sharpbits/missing-factorization.md",
                "Stack Overflow in Message Computations" => "manuals/sharpbits/stack-overflow-inference.md",
                "Using `=` instead of `:=` for deterministic nodes" => "manuals/sharpbits/usage-colon-equality.md"
            ]
        ],
        "Examples" => "examples/overview.md",
        "Contributing" => [
            "Contribution guide" => "contributing/guide.md",
            "Contribution guidelines" => "contributing/guidelines.md",
            "Contributing to the documentation" => "contributing/new-documentation.md",
            "Contributing to the examples" => "contributing/new-example.md",
            "Exported methods" => "contributing/exported-methods.md",
            "Publishing a new release" => "contributing/new-release.md"
        ]
    ]
)

# Function to inject keywords meta tag into HTML files
function inject_keywords_meta()
    # Define keywords for the documentation
    keywords = "Julia, Bayesian inference, factor graph, message passing, probabilistic programming, reactive programming, RxInfer"
    base_url = "https://docs.rxinfer.com/stable"

    # Meta tags to inject
    meta_tags = """
    <meta name="keywords" content="$(keywords)">
    <link rel="sitemap" type="application/xml" title="Sitemap" href="$(base_url)/sitemap.xml">"""

    # List of files to exclude
    exclude_files = ["googlef2b9004e34bc8cf4.html"]

    # Process all HTML files in the build directory
    for (root, _, files) in walkdir("docs/build")
        for file in files
            if endswith(file, ".html") && !(file in exclude_files)
                filepath = joinpath(root, file)
                content = read(filepath, String)

                # Insert meta tags before </head>
                new_content = replace(content, r"</head>" => meta_tags * "</head>")

                # Write the modified content back
                write(filepath, new_content)
            end
        end
    end
end

# Function to generate sitemap.xml
function generate_sitemap()
    base_url = "https://docs.rxinfer.com/stable"
    sitemap_content = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">"""

    # List of files to exclude
    exclude_files = ["googlef2b9004e34bc8cf4.html", "404.html", "search_index.js"]

    # Current date in W3C format
    current_date = Dates.format(Dates.now(), "yyyy-mm-dd")

    # Process all HTML files in the build directory
    for (root, _, files) in walkdir("docs/build")
        for file in files
            if endswith(file, ".html") && !(file in exclude_files)
                # Get relative path from build directory
                rel_path = relpath(joinpath(root, file), "docs/build")
                # Convert Windows path separators if present
                url_path = replace(rel_path, '\\' => '/')
                # Remove index.html from the end if present
                url_path = replace(url_path, r"/index.html$" => "/")
                # Remove .html from the end of all other files
                url_path = replace(url_path, r"\.html$" => "")

                # Construct full URL
                full_url = string(base_url, "/", url_path)

                # Add URL entry to sitemap
                sitemap_content *= """
    <url>
        <loc>$(full_url)</loc>
        <lastmod>$(current_date)</lastmod>
        <changefreq>weekly</changefreq>
        <priority>0.8</priority>
    </url>"""
            end
        end
    end

    sitemap_content *= "\n</urlset>"

    # Write sitemap to the build directory
    write("docs/build/sitemap.xml", sitemap_content)
end

# Call the functions after makedocs
inject_keywords_meta()
generate_sitemap()

deploydocs(; repo="github.com/ReactiveBayes/RxInfer.jl", devbranch="main", forcepush=true, cname="docs.rxinfer.com")
