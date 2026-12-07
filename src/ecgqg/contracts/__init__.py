"""A1 Contracts: every cross-service data format of section 4, validated on every
read and write. Depends on numpy and pydantic (plus OpenCV for the JPEG codec of the
straightened image and pyarrow for parquet tables, imported lazily)."""

from .bundle import (
    BundleManifest,
    CalibrationFile,
    OperatingPoint,
    load_calibration,
    load_manifest,
    save_calibration,
    save_manifest,
    sha256_file,
)
from .digitizer import (
    DigitizerResult,
    ImageFailure,
    Region,
    canonical_straightened,
    load_digitizer_result,
    load_image_failure,
    save_digitizer_result,
    save_image_failure,
)
from .errors import ContractError
from .lead_input import LeadInput
from .output import (
    ImageSummary,
    LeadSummary,
    RunReport,
    load_run_report,
    load_summary,
    save_run_report,
    save_summary,
)
from .provenance import Provenance, check_provenance, current_code_commit
from .splits import SplitFile, load_splits, save_splits, split_hash
from .tables import LabelRow, PredictionRow, load_labels, load_predictions, save_labels, save_predictions
from .versions import *  # noqa: F401,F403  (names and constants shared by all formats)
