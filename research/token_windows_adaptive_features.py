"""Explicit config; unchanged initial train-only scaler and output window geometry."""
from research.token_windows_features import Scale as InitialScale, windows as initial_windows
from research.token_windows_candidate_config import complete_config, config_fingerprint, proposal_config
from research.token_windows_adaptive__support import verify_case_cache


def windows(row,config):
    config=complete_config(config)
    verify_case_cache(row)
    return initial_windows(row,config)


class Scale(InitialScale):
    def fit(self,rows,config):
        config=complete_config(config)
        for row in rows:
            verify_case_cache(row)
        return super().fit(rows,config)
