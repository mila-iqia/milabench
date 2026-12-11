import os
import re
from pathlib import Path

from ..syslog import syslog
from ..capability import is_system_capable


def _expected_logfiles(packs, repeat):
    from ..multi import make_execution_plan

    files = []

    for index in range(repeat):
        for pack in packs.values():
            # System is not capable of running benchmarks
            if not is_system_capable(pack):
                continue

            plan = make_execution_plan(pack, index, repeat)
            plan_files = []

            for exec in plan.executors:
                epack = exec.pack
                plan_files.append(epack.logfile("data").name)
            
            files.append((plan, plan_files))

    return files


def retry_failed_default():
    """Rerun on resume the benchmarks that ended with an error too (not only the interrupted ones):
    MILABENCH_RESUME_RETRY_FAILED=1"""
    return os.getenv("MILABENCH_RESUME_RETRY_FAILED", "0") == "1"


def is_run_complete(runfolder, logfiles, missing=None, retry_failed=True):
    """True when none of `logfiles` needs to run again; `missing` gets the ones that do.

    A log needs to run again when it is missing or was interrupted (no end event: the job was
    preempted or killed). A benchmark that ended with an error only when `retry_failed`.
    """
    from ..report import read

    if missing is None:
        missing = []

    for logfile in logfiles:
        full_path = os.path.join(runfolder, logfile)

        if not os.path.exists(full_path):
            missing.append(logfile)
            continue

        status = read.fetch_benchmark_status(full_path)
        if status == "success" or (status == "failed" and not retry_failed):
            continue

        missing.append(logfile)

    return len(missing) == 0


# the files a benchmark writes in its run folder, one per pipe: <tag>.data, <tag>.stderr, ...
LOG_PIPES = ("data", "stderr", "stdout")


def set_aside_logs(runfolder, logfiles):
    """Rename the logs of an attempt that runs again (<tag>.data -> <tag>.data.interrupted.<n>).

    The logs are opened in append mode: the new attempt would be written after the interrupted
    one, in the same file. Renamed, the reports and the publish (which read *.data) skip them.
    """
    moved = []
    for logfile in logfiles:
        tag = logfile[: -len(".data")] if logfile.endswith(".data") else logfile
        for pipe in LOG_PIPES:
            path = os.path.join(runfolder, f"{tag}.{pipe}")
            if not os.path.exists(path):
                continue
            index = 1
            while os.path.exists(f"{path}.interrupted.{index}"):
                index += 1
            os.rename(path, f"{path}.interrupted.{index}")
            moved.append(path)
    return moved


def resume_from_files(packs, runfolder, repeat):
    if repeat > 1:
        print("repeat > 1 is not supported")

    expected = _expected_logfiles(packs, repeat)

    missing = []
    for plan, logfiles in expected:
        if not is_run_complete(runfolder, logfiles):
            missing.append(plan)
        
    return missing


def full_run(packs, repeat):
    """"Build run plans for the entire benchmarking suite"""
    expected = _expected_logfiles(packs, repeat)

    missing = []
    for plan, _ in expected:
        missing.append(plan)
        
    return missing


def find_matching_runfolder(base, run_name):
    """The run folder of `base` matching the run name pattern ("name.{time}"), None if there is none"""

    pattern = re.sub(r"\{[^}]+\}", "*", run_name)

    base = Path(base)

    matches = [m for m in base.glob(pattern) if m.is_dir()]

    if len(matches) > 1:
        raise RuntimeError(
            f"Cannot resume, found multiple runs matching {run_name}: "
            + ", ".join(sorted(m.name for m in matches))
        )

    if not matches:
        return None

    return matches[0].name


def resume_as_bench_selector(packs, base, run_name, retry_failed=None):
    """The packs of `packs` that still have to run in the run folder base/run_name.

    Finished benchmarks are skipped (failed ones too, unless `retry_failed`,
    default: MILABENCH_RESUME_RETRY_FAILED). The logs of the ones that run again are set aside first.
    """
    from ..multi import make_execution_plan
    run_folder = os.path.join(base, run_name)

    if retry_failed is None:
        retry_failed = retry_failed_default()

    if not os.path.isdir(run_folder):
        syslog("Resume: no run folder {run_folder}, running everything", run_folder=run_folder)

    filtered_packs = {}
    for name, pack in packs.items():
        # System is not capable of running benchmarks
        if not is_system_capable(pack):
            continue

        plan = make_execution_plan(pack, 0, 1)
        logfiles = []
        for exec in plan.executors:
            epack = exec.pack
            logfiles.append(epack.logfile("data").name)

        if not is_run_complete(run_folder, logfiles, retry_failed=retry_failed):
            filtered_packs[name] = pack
            if os.path.isdir(run_folder):
                set_aside_logs(run_folder, logfiles)
        else:
            syslog(f"Skipping benchmark {name}, finished run found")

    return filtered_packs


def schedule_run(packs, base, run_name, repeat, resume):
    if "{"  in run_name and "}" in run_name:
        run_pat = run_name
        found = find_matching_runfolder(base, run_name)
        if found is not None:
            run_name = found
            syslog("Found run to resume {run_pat} => {run_name}", run_pat=run_pat, run_name=run_name)

    runfolder = os.path.join(base, run_name)

    if resume and not os.path.exists(runfolder):
        syslog("Requested resume on an non existing folder {runfolder}", runfolder=runfolder)

    if resume:
        return resume_from_files(packs, runfolder, repeat)
    else:
        return full_run(packs, repeat)


def main():
    from milabench.common import assemble_config, get_pack
    import tqdm

    config = "/home/delaunap/work/milabench_dev/milabench/config/vllm.yaml"

    p = "/home/delaunap/work/milabench_dev/projects/hypertec/nvl/p600.o350.2026-01-07_14-27-23"

    run_name =  os.path.basename(p)
    # run_name = "p600.o350.{time}" 
    base_path = os.path.dirname(p)

    config = assemble_config(run_name, config, base_path)

    packs = {name: get_pack(defn) for name, defn in config.items()}

    for i in tqdm.tqdm(schedule_run(packs, base_path, run_name, repeat=1, resume=True)):
        # print(i)
        pass

if __name__ == "__main__":
    main()