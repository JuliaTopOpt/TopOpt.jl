using Documenter, TopOpt
using DocumenterCitations
using DocumenterCodeBlocks

bib = CitationBibliography(joinpath(@__DIR__, "biblio", "ref.bib"))

const SITE_DESCRIPTION = "TopOpt.jl documentation: topology optimization in Julia with continuum and truss finite-element analysis, density and level-set methods, and automatic differentiation."

const SEO_HEAD = Documenter.RawHTMLHeadContent(
    """
    <meta property="og:type" content="website">
    <meta property="og:site_name" content="TopOpt.jl">
    <script type="application/ld+json">
    {
      "@context": "https://schema.org",
      "@graph": [
        {
          "@type": "WebSite",
          "@id": "https://topopt.dev/#website",
          "url": "https://topopt.dev/stable/",
          "name": "TopOpt.jl",
          "description": "TopOpt.jl documentation: topology optimization in Julia with continuum and truss finite-element analysis, density and level-set methods, and automatic differentiation.",
          "inLanguage": "en"
        },
        {
          "@type": "SoftwareSourceCode",
          "@id": "https://topopt.dev/#software",
          "name": "TopOpt.jl",
          "description": "Topology optimization framework for Julia with continuum and truss finite-element analysis, density-based and level-set methods, and automatic differentiation.",
          "url": "https://topopt.dev/stable/",
          "codeRepository": "https://github.com/JuliaTopOpt/TopOpt.jl",
          "programmingLanguage": "Julia",
          "license": "https://github.com/JuliaTopOpt/TopOpt.jl/blob/master/LICENSE.md"
        }
      ]
    }
    </script>
    """,
)

makedocs(;
    sitename="TopOpt.jl",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", nothing) == "true",
        canonical="https://topopt.dev/stable",
        description=SITE_DESCRIPTION,
        assets=[
            "assets/favicon.ico",
            Documenter.RawHTMLHeadContent(
                """<script defer src="https://cloud.umami.is/script.js" data-website-id="7300c93b-b14c-4fc0-bd69-8c1bfc0dcddf"></script>""",
            ),
            SEO_HEAD,
        ],
    ),
    doctest=true,
    checkdocs=:all,
    plugins=[bib, CodeBlocks()],
    pages=[
        "Home" => "index.md",
        "Tutorials" => "tutorials/index.md",
        "Theory book" => "book.md",
        "Problem types" => [
            "Continuum" => "reference/TopOptProblems.md",
            "Truss" => "reference/TrussTopOptProblems.md",
        ],
        "Differentiable functions" => "functions.md",
        "API Reference" => [
            "FEA solvers" => "reference/FEA.md",
            "Functions" => "reference/Functions.md",
            "Filters" => "reference/CheqFilters.md",
            "Algorithms" => "reference/Algorithms.md",
            "Utilities" => "reference/Utilities.md",
            "Level-set (OpenLSTO)" => "reference/OpenLSTO.md",
            "Level-set (standard optimization)" => "reference/LevelSet.md",
        ],
        "Bibliography" => "bibliography.md",
    ],
)
