using Coverage
coverage = process_folder()
push!(coverage, process_folder("ext")...)

LCOV.writefile("lcov.info", coverage)

coverage = merge_coverage_counts(
    coverage,
    filter!(
        let prefixes = (joinpath(pwd(), "src", ""), joinpath(pwd(), "ext", ""))
            c -> any(p -> startswith(c.filename, p), prefixes)
        end,
        LCOV.readfolder("test"),
    ),
)
covered_lines, total_lines = get_summary(coverage)
@show covered_lines, total_lines
