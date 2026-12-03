"""Command-line entry point for Fast Myo typing."""

from atpase.typing import (
    CENTROIDS, LocalFit, classify, color_calls, fit_neighborhood, fragment_ids, main,
    resolve_fits, review_panel, run, summarize, verify_mask, write_report,
)


if __name__ == "__main__":
    main()
