"""PREP preprocessing of resting-state EEG recordings, one dataset at a time.

For every subject folder (sub-* or S###) the resting-state EEG files (.fif, .edf, .set, .eeg)
are loaded, assigned a standard electrode montage, referenced as stated in the dataset
metadata and cleaned with the PyPREP pipeline (line-noise removal, bad-channel detection
and interpolation, robust re-referencing). The result is saved as <file>_prep.fif together
with the dataset metadata. Files that already have a _prep.fif are skipped.

Inputs:  a dataset folder (--data_dir) with one folder per subject (sub-* or S###) holding the resting-state EEG
         file(s) and, next to each, the BIDS sidecar JSON with the keys SamplingFrequency, PowerLineFrequency,
         EEGReference and EEGPlacementScheme. The user prepares one such folder per run (for example one for the
         training recordings and one for the test recordings).
Outputs: <file>_prep.fif next to each recording, in the folder named by --save_dir.

BrainVision recordings with a missing or empty marker-file entry have their .vhdr header
corrected, and a dummy .vmrk file is created, in the raw data folder.

Usage:
    python prep_eeg.py --data_dir /path/to/dataset [--save_dir PREP_v2]
"""

import argparse
import json
import os
import re

import mne
import numpy as np
import pandas as pd
from pyprep.prep_pipeline import PrepPipeline


def fix_vhdr_references(vhdr_path):
    vhdr_dir = os.path.dirname(vhdr_path)
    base_name = os.path.splitext(os.path.basename(vhdr_path))[0]

    correct_eeg_file = f"{base_name}.eeg"
    correct_marker_file = f"{base_name}.vmrk"

    correct_eeg_path = os.path.join(vhdr_dir, correct_eeg_file)
    correct_marker_path = os.path.join(vhdr_dir, correct_marker_file)

    if not os.path.isfile(correct_eeg_path):
        raise FileNotFoundError(f"Expected EEG file not found: {correct_eeg_path}")
    if not os.path.isfile(correct_marker_path):
        raise FileNotFoundError(f"Expected marker file not found: {correct_marker_path}")

    with open(vhdr_path, 'r') as file:
        lines = file.readlines()

    updated = False
    with open(vhdr_path, 'w') as file:
        for line in lines:
            if line.startswith('DataFile=') and correct_eeg_file not in line:
                file.write(f'DataFile={correct_eeg_file}\n')
                updated = True
            elif line.startswith('MarkerFile=') and correct_marker_file not in line:
                file.write(f'MarkerFile={correct_marker_file}\n')
                updated = True
            else:
                file.write(line)

    if updated:
        print(f"Updated DataFile and/or MarkerFile references in {vhdr_path}")
    else:
        print(f"References in {vhdr_path} are already correct.")


def rename_incorrect_preprocessed(subject_save_path, correct_filename):
    """
    Check if the specific preprocessed file exists in subject_save_path.

    - If the file with correct_filename exists, skip reprocessing.
    - If a file for the same task exists with a different name, rename it.
    - If no relevant file exists, proceed with preprocessing.

    Returns:
        True if the file is already preprocessed (either found or renamed),
        False if preprocessing is needed.
    """
    correct_path = os.path.join(subject_save_path, correct_filename)
    existing_fif_files = [f for f in os.listdir(subject_save_path) if f.endswith(".fif")]

    if correct_filename in existing_fif_files:
        print(f"[SKIP] Found existing preprocessed file with correct name: {correct_filename}")
        return True

    task_prefix = os.path.splitext(correct_filename)[0].split('_prep')[0]
    mismatched_files = [f for f in existing_fif_files if f.startswith(task_prefix) and f != correct_filename]

    if mismatched_files:
        existing_path = os.path.join(subject_save_path, mismatched_files[0])
        print(f"[RENAME] Found preprocessed file with incorrect name: {mismatched_files[0]}")
        print(f"Renaming to: {correct_filename}")
        os.rename(existing_path, correct_path)
        return True

    print(f"No preprocessed file found for {correct_filename}. Proceeding with preprocessing.")
    return False


def get_session_folders(sub_folder_path):
    """Retrieve session folders starting with 'ses-'."""
    return [
        sf
        for sf in os.listdir(sub_folder_path)
        if sf.startswith("ses-") and os.path.isdir(os.path.join(sub_folder_path, sf))
    ]


def ensure_vmrk_file(eeg_file_path):
    """
    Ensures the corresponding .vhdr file references a dummy .vmrk file if MarkerFile= is empty.
    If a .vmrk file doesn't exist, create a dummy one.
    """
    base_path = os.path.splitext(eeg_file_path)[0]
    vhdr_file = base_path + '.vhdr'
    vmrk_file = base_path + '.vmrk'
    eeg_file_name = os.path.basename(base_path) + '.eeg'
    vmrk_file_name = os.path.basename(base_path) + '.vmrk'

    if not os.path.isfile(vhdr_file):
        print(f"[ERROR] No .vhdr file found for {eeg_file_path}, cannot fix marker reference.")
        return

    try:
        with open(vhdr_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"[ERROR] Could not read {vhdr_file}: {e}")
        return

    marker_line_found = False
    marker_updated = False
    new_lines = []

    for line in lines:
        lower_line = line.strip().lower()
        if lower_line.startswith('markerfile='):
            marker_line_found = True
            marker_value = line.strip().split('=', 1)[-1].strip()
            if not marker_value:
                new_lines.append(f"MarkerFile={vmrk_file_name}\n")
                marker_updated = True
            else:
                new_lines.append(line)
        else:
            new_lines.append(line)

    if not marker_line_found:
        for i, line in enumerate(new_lines):
            if line.strip().lower().startswith('[common infos]'):
                new_lines.insert(i + 1, f'MarkerFile={vmrk_file_name}\n')
                marker_updated = True
                break
        else:
            new_lines.insert(0, f'MarkerFile={vmrk_file_name}\n')
            marker_updated = True

    if marker_updated:
        try:
            with open(vhdr_file, 'w', encoding='utf-8') as f:
                f.writelines(new_lines)
            print(f"[INFO] Updated MarkerFile reference in {vhdr_file}")
        except Exception as e:
            print(f"[ERROR] Could not write to {vhdr_file}: {e}")
            return

    if marker_updated and not os.path.isfile(vmrk_file):
        try:
            with open(vmrk_file, 'w', encoding='utf-8') as vmrk_f:
                vmrk_f.write("Brain Vision Data Exchange Marker File, Version 1.0\n\n")
                vmrk_f.write("[Common Infos]\n")
                vmrk_f.write(f"DataFile={eeg_file_name}\n\n")
                vmrk_f.write("[Marker Infos]\n\n")
                vmrk_f.write("[Coordinates]\n")
            print(f"[INFO] Created dummy vmrk file: {vmrk_file}")
        except Exception as e:
            print(f"[ERROR] Could not create dummy vmrk file {vmrk_file}: {e}")


def load_raw_eeg(eeg_file_path):
    """
    Load raw EEG data from various file formats, inferring auxiliary files automatically.

    Supported Formats:
    - BrainVision: .eeg (requires .vhdr and optionally _channels.tsv)
    - EDF: .edf
    - BioSemi: .bdf
    - EEGLAB: .set
    - MNE: .fif

    Parameters
    ----------
    eeg_file_path : str
        Path to the EEG data file.

    Returns
    -------
    raw : mne.io.Raw
        The raw EEG data with metadata applied if available.
    """

    if not os.path.isfile(eeg_file_path):
        raise FileNotFoundError(f"EEG file not found: {eeg_file_path}")

    base_name = os.path.splitext(eeg_file_path)[0]
    file_dir = os.path.dirname(eeg_file_path)

    ext = os.path.splitext(eeg_file_path)[-1].lower()
    raw = None

    if ext == '.edf':
        print(f"Loading EDF file: {eeg_file_path}")
        raw = mne.io.read_raw_edf(eeg_file_path, preload=True)

    elif ext == '.eeg':
        vhdr_file = base_name + '.vhdr'
        tsv_file = base_name.replace('_eeg', '') + '_channels.tsv'

        if not os.path.isfile(vhdr_file):
            raise FileNotFoundError(f"Header file (.vhdr) not found for: {eeg_file_path}")

        ensure_vmrk_file(eeg_file_path)

        print(f"Loading BrainVision file: {vhdr_file}")
        raw = mne.io.read_raw_brainvision(vhdr_file, misc='auto', preload=True)

        if os.path.isfile(tsv_file):
            print(f"Loading channel metadata from: {tsv_file}")
            channels_tsv = pd.read_csv(tsv_file, sep='\t')

            required_columns = ['name', 'type', 'units']
            if not all(col in channels_tsv.columns for col in required_columns):
                raise ValueError(f"The .tsv file must contain {required_columns} columns.")

            channel_mapping = {raw.info['ch_names'][i]: ch for i, ch in enumerate(channels_tsv['name'])}
            raw.rename_channels(channel_mapping)
            ch_dict_map = dict(zip(channels_tsv['name'], channels_tsv['type'].str.lower()))
            raw.set_channel_types(ch_dict_map)

        elif os.path.isfile(vhdr_file):
            print(f"Loading channel metadata from: {vhdr_file}")

            channel_types = {
                "eog": ["HEOGL", "HEOGR", "VEOGb", "VEOG"],
                "ecg": ["ECG"],
                "emg": ["EMG"],
                "misc": ["GSR", "Resp", "Temp"],
            }

            ch_names = raw.ch_names
            ch_types = {ch: "eeg" for ch in ch_names}

            for ch_type, ch_list in channel_types.items():
                for ch in ch_names:
                    if ch in ch_list:
                        ch_types[ch] = ch_type

            raw.set_channel_types(ch_types)
        else:
            print(f"No matching _channels.tsv found for {eeg_file_path}. Proceeding without channel metadata.")

    elif ext == '.bdf':
        print(f"Loading BioSemi BDF file: {eeg_file_path}")
        raw = mne.io.read_raw_bdf(eeg_file_path, preload=True)

    elif ext == '.set':
        try:
            from pymatreader import read_mat
            print(f"Loading EEGLAB file with pymatreader: {eeg_file_path}")
            raw = mne.io.read_raw_eeglab(eeg_file_path, preload=False)
        except ImportError:
            raise ImportError("pymatreader is required for loading EEGLAB files. Please install it using 'pip install pymatreader'.")
        except Exception as e:
            print(f"Failed to load EEGLAB file with pymatreader. Error: {e}")
            raise ValueError(f"Failed to process EEGLAB file: {e}")

    elif ext == '.fif':
        print(f"Loading MNE FIF file: {eeg_file_path}")
        raw = mne.io.read_raw_fif(eeg_file_path, preload=True)

    else:
        raise ValueError(f"Unsupported file format: {ext}")

    print("EEG data successfully loaded.")
    return raw


def standardize_ch_list(original_list, reference_list, raw):
    """
    Standardize strings in the original list based on case-insensitive matches to a reference list.

    Returns
    -------
    raw : mne.io.Raw
        Raw instance with renamed channels if matches found.
    reference_list : list
        The same reference list (for convenience).
    """
    standardized_list = []
    for item in original_list:
        matched = next((ref for ref in reference_list if ref.lower() == item.lower()), None)
        if matched:
            standardized_list.append(matched)
        else:
            standardized_list.append(item)
            print(f"No montage match found for channel '{item}'. Keeping name as is.")

    mapping = dict(zip(raw.ch_names, standardized_list))
    raw.rename_channels(mapping)
    return raw, reference_list


def check_and_label_channels(raw, reference_list):
    """
    Check channel types in the raw object and relabel non-EEG channels as 'misc'
    if their type is unrecognized or unsupported.
    """
    for ch_name, ch_type in zip(raw.info['ch_names'], raw.get_channel_types()):
        if ch_name not in reference_list:
            raw.set_channel_types({ch_name: 'misc'})
        if ch_type != 'eeg':
            print(f"Channel '{ch_name}' is of type '{ch_type}'.")
            if ch_type not in ['ecg', 'eog', 'stim', 'emg', 'seeg', 'dbs', 'ecog']:
                print(f"Relabeling channel '{ch_name}' as 'misc'.")
                raw.set_channel_types({ch_name: 'misc'})

    print("Channel type checking and labeling complete.")
    return raw


def apply_montage(raw, montage_name, metadata=None):
    """
    Apply a montage to the raw object. If montage_name is not found,
    attempt to create a custom montage from metadata or raw digitization points.
    """
    available_montages = mne.channels.get_builtin_montages()

    if montage_name in available_montages or ("standard_" + montage_name) in available_montages:
        if montage_name in available_montages:
            selected_montage = montage_name
        else:
            selected_montage = "standard_" + montage_name
        montage = mne.channels.make_standard_montage(selected_montage)
        raw.set_montage(montage)
        print(f"Applied standard montage: {selected_montage}")
    else:
        print(f"Montage '{montage_name}' not found. Attempting to create a custom montage...")
        if metadata:
            ch_names = metadata.get('ch_names', [])
            pos = metadata.get('pos', [])
            if ch_names and pos:
                montage = mne.channels.make_dig_montage(ch_pos=dict(zip(ch_names, pos)))
                print("Created montage from metadata.")
            else:
                raise ValueError("Invalid metadata format: 'ch_names' and 'pos' are required.")
        else:
            dig = raw.info.get('dig')
            if dig:
                montage = mne.channels.make_dig_montage(dig=dig)
                print("Created montage from raw digitization points.")
            else:
                raise ValueError("No digitization points found in raw and no montage metadata provided.")
        raw.set_montage(montage)

    return raw


def set_custom_reference(raw, eeg_reference):
    """
    Sets the EEG reference on the raw object based on the reference information.
    """
    print(f"Reference information: {eeg_reference}")

    if not isinstance(eeg_reference, str):
        eeg_reference = str(eeg_reference).lower()

    if "common" in eeg_reference.lower():
        return raw
    elif "average" in eeg_reference.lower():
        print("Applying average reference.")
        raw.set_eeg_reference(ref_channels='average', projection=False)
    elif "linked mastoid" in eeg_reference.lower():
        if {"M1", "M2"}.issubset([c.upper() for c in raw.ch_names]):
            print("Re-referencing to linked mastoid reference (M1, M2).")
            raw.set_eeg_reference(ref_channels=["M1", "M2"])
        else:
            print("Linked mastoid reference not found. Using average reference.")
            raw.set_eeg_reference(ref_channels="average")
    elif "tp9" in [ch.lower() for ch in raw.ch_names]:
        print("Using 'TP9' as the reference.")
        tp9_name = [ch for ch in raw.ch_names if ch.lower() == "tp9"][0]
        raw.set_eeg_reference(ref_channels=[tp9_name], projection=False)
    elif "m2" in [ch.lower() for ch in raw.ch_names]:
        if "m1" in [ch.lower() for ch in raw.ch_names]:
            m2_name = [ch for ch in raw.ch_names if ch.lower() == "m2"][0]
            m1_name = [ch for ch in raw.ch_names if ch.lower() == "m1"][0]
            print("Re-referencing to linked mastoid reference (M1, M2).")
            raw.set_eeg_reference(ref_channels=[m1_name, m2_name])
        else:
            m2_name = [ch for ch in raw.ch_names if ch.lower() == "m2"][0]
            print("Using 'M2' as reference.")
            raw.set_eeg_reference(ref_channels=[m2_name], projection=False)
    else:
        print(f"Unrecognized reference '{eeg_reference}'. Defaulting to average reference.")
        raw.set_eeg_reference(ref_channels="average")

    return raw


def preprocess_with_prep(raw, line_freq, sfreq, eeg_reference):
    """
    Run PREP pipeline on the raw EEG data.
    """

    try:
        line_freq = round(float(line_freq)) if line_freq else 50
    except (ValueError, TypeError):
        print(f"Invalid line_freq value '{line_freq}'. Defaulting to 50 Hz.")
        line_freq = 50

    nyq_freq = min(300, raw.info['sfreq'] / 2)

    prep_params = {
        'ref_chs': 'eeg',
        'reref_chs': 'eeg',
        'line_freqs': np.arange(line_freq, nyq_freq, line_freq),
        'reref_type': [eeg_reference],
    }
    try:
        prep = PrepPipeline(raw, prep_params, montage=raw.get_montage())
        prep.fit()
        return prep
    except Exception as e:
        print(f"[SKIP] Error processing: {e}")
        prep = None
        return prep


def check_keywords_in_filename(filename, keywords):
    """Check if any of the keywords exist in the filename, case-insensitively."""
    filename_lower = filename.lower()
    return any(keyword.lower() in filename_lower for keyword in keywords)


def check_keywords_in_metadata(metadata, keywords):
    """Recursively check if any of the keywords exist in the metadata, case-insensitively."""

    keywords_lower = [keyword.lower() for keyword in keywords]

    if isinstance(metadata, dict):
        return any(check_keywords_in_metadata(value, keywords_lower) for value in metadata.values())
    elif isinstance(metadata, list):
        return any(check_keywords_in_metadata(item, keywords_lower) for item in metadata)
    elif isinstance(metadata, str):
        metadata_lower = metadata.lower()
        return any(keyword in metadata_lower for keyword in keywords_lower)
    elif isinstance(metadata, str):
        metadata_lower = metadata.lower()
        return any(keyword in metadata_lower for keyword in keywords_lower)
    else:
        return False


def separate_non_eeg_channels(raw, eeg_metadata):
    """
    Separate non-EEG channels from the EEG data matrix while retaining their
    information (type, unit, and data) based on existing metadata.
    """
    non_eeg_info = {
        'ch_names': [],
        'ch_types': [],
        'units': [],
        'data': []
    }

    for idx in range(len(raw.info['ch_names'])):
        ch_name = raw.info['ch_names'][idx]
        ch_type = raw.get_channel_types()[idx]

        if ch_type != 'eeg':
            channel_metadata = eeg_metadata.get(ch_name, {})
            non_eeg_info['ch_names'].append(ch_name)
            non_eeg_info['ch_types'].append(ch_type)
            non_eeg_info['units'].append(channel_metadata.get('unit', 'unknown'))
            non_eeg_info['data'].append(raw.get_data(picks=[idx]))

    return raw, non_eeg_info


def metadata_brainvision(eeg_folder, subj=None):
    """
    Extracts metadata from a BrainVision .vhdr file in the given EEG folder.
    """
    vhdr_file_correct = subj + ".vhdr"
    vhdr_path = os.path.join(eeg_folder,vhdr_file_correct )

    vhdr_files = [f for f in os.listdir(eeg_folder) if f.endswith(".vhdr")]

    if not vhdr_files:
        print(f"No .vhdr file found in {eeg_folder}!")
        return None

    fix_vhdr_references(vhdr_path)

    try:
        raw = mne.io.read_raw_brainvision(vhdr_path, preload=True)
        metadata = {
            "VHDR_File": vhdr_files[0],
            "SamplingFrequency": raw.info["sfreq"],
            "NumberOfChannels": len(raw.info["ch_names"]),
            "EEGChannelNames": raw.info["ch_names"],
            "RecordingDate": raw.info["meas_date"].isoformat() if raw.info["meas_date"] is not None else 'n/a',
            "HighpassFilter": raw.info["highpass"],
            "LowpassFilter": raw.info["lowpass"],
            "Task": "resting state"
        }
        return metadata
    except Exception as e:
        print(f"Error reading {vhdr_path}: {e}")
        return None


def process_subject(session_path, eeg_files, json_files, save_dir, sub_folder, session_folder=None):
    """Process EEG files for a given subject and session."""
    for eeg_file in eeg_files:
        eeg_file_path = os.path.join(session_path, eeg_file)
        eeg_metadata = None
        correct_filename = f"{os.path.splitext(eeg_file)[0]}_prep.fif"

        if session_folder is None:
            subject_save_path = os.path.join(save_dir, sub_folder)
        else:
            subject_save_path = os.path.join(save_dir, sub_folder, session_folder)

        os.makedirs(subject_save_path, exist_ok=True)

        # Skip recordings that already have a preprocessed file
        already_preprocessed = rename_incorrect_preprocessed(subject_save_path, correct_filename)
        if already_preprocessed:
            continue

        # Metadata: JSON sidecar of the recording, else the BrainVision header
        for json_file in json_files:
            if json_file.startswith(os.path.splitext(eeg_file)[0]):
                json_path = os.path.join(session_path, json_file)
                with open(json_path, 'r', encoding='utf-8') as f:
                    eeg_metadata = json.load(f)

                break

        if eeg_metadata is None:
            print(f"No metadata JSON file found for {eeg_file}, trying BrainVision extraction (.vhdr) ...")
            eeg_metadata = metadata_brainvision(session_path,os.path.splitext(eeg_file)[0])

        print(f"[NEW PREPROCESS] Processing: {eeg_file_path}")

        # Keep only resting-state recordings, identified by keywords in the metadata or the file name
        keywords = ['rs', 'resting EEG', 'rest', 'baseline', 'bl', 'base', 'eyes closed', 'eyes open', 'ec', 'eo', 'e.c.', 'e.o.',  'eyesclosed', 'eyesopen','resting state', 'rseeg', 'eo_run' ,'ec_run']
        rest_key = check_keywords_in_metadata(eeg_metadata, keywords)
        rest_key2 = check_keywords_in_filename(eeg_file, keywords)

        if not ( rest_key or rest_key2):
            print(f"No RESTING STATE keywords in {eeg_file}, skipping.")
            continue

        sfreq = eeg_metadata.get("SamplingFrequency")
        line_freq = eeg_metadata.get("PowerLineFrequency")

        sfreq = float(sfreq) if sfreq else None
        line_freq = float(line_freq) if line_freq else None

        print(f"Processing RESTING STATE EEG file: {eeg_file_path}")

        raw = load_raw_eeg(eeg_file_path)

        # Montage: GSN-HydroCel-129 for 129-channel EGI recordings, otherwise the dataset's
        # EEGPlacementScheme, falling back to the 10-20 or 10-05 system by channel count
        mne_montages = mne.channels.get_builtin_montages()

        if len(raw.ch_names) == 129 and all(ch.startswith('E') for ch in raw.ch_names[0:128]):
            montage_scheme = 'GSN-HydroCel-129'
            montage = mne.channels.make_standard_montage(montage_scheme)
        else:
            montage_scheme = eeg_metadata.get("EEGPlacementScheme", None) if 'eeg_metadata' in locals() else None

            if not montage_scheme or montage_scheme.strip().lower() in ['', 'n/a', 'none']:
                print("No valid 'EEGPlacementScheme' found. Defaulting to 'standard_1020'.")
                montage_scheme = 'standard_1020' if len(raw.ch_names) <= 94 else 'standard_1005'

            elif montage_scheme not in mne_montages:
                if any(keyword in montage_scheme.lower() for keyword in ['standard', '10', '20']):
                    print(f"Unrecognized montage '{montage_scheme}' in metadata. Defaulting based on channel count.")
                    montage_scheme = 'standard_1020' if len(raw.ch_names) <= 94 else 'standard_1010'
                else:
                    print(f"'{montage_scheme}' is not a recognized montage and lacks standard indicators.")
                    montage_scheme = 'standard_1020'

            montage = mne.channels.make_standard_montage(montage_scheme)

        rename_dict = {k: v for k, v in {'FP1': 'Fp1', 'FP2': 'Fp2'}.items() if k in raw.ch_names}
        raw.rename_channels(rename_dict)
        raw.set_montage(montage)
        print(f"Applied montage: {montage_scheme}")

        target_montage_channels = mne.channels.make_standard_montage(montage_scheme).ch_names
        raw, reference_list = standardize_ch_list(raw.ch_names, target_montage_channels, raw)

        raw = check_and_label_channels(raw, reference_list)

        raw = apply_montage(raw, montage_scheme, eeg_metadata)

        # Non-EEG channels are labelled and separated before PREP
        raw, non_eeg_info = separate_non_eeg_channels(raw, eeg_metadata)

        # Reference stated in the dataset metadata, then PREP (line noise, bad channels, robust re-reference)
        eeg_reference = eeg_metadata.get("EEGReference", "average")
        raw = set_custom_reference(raw, eeg_reference)

        prep = preprocess_with_prep(raw, line_freq, sfreq, eeg_reference)

        if prep is None:
            continue

        preprocessed_data = prep.raw
        print(f"Montage applied successfully for {eeg_file_path}")
        print(f"Preprocessing complete for {eeg_file_path}")

        preprocessed_data.info['description'] = json.dumps(eeg_metadata, skipkeys= True )

        if session_folder is None:
            subject_save_path = os.path.join(save_dir, sub_folder)
        else:
            subject_save_path = os.path.join(save_dir, sub_folder, session_folder)

        os.makedirs(subject_save_path, exist_ok=True)

        out_path = os.path.join(subject_save_path, correct_filename)

        preprocessed_data.save(out_path, overwrite=True)
        print(f"Preprocessed file saved to: {out_path}")


def process_subject_folder(sub_folder_path, save_dir_full, sub_folder):
    """Process the EEG files of one subject folder, session by session."""
    session_folders = get_session_folders(sub_folder_path)

    eeg_fold_keywords = ["eeg", "RSEEG" , "rseeg" , "EEG"]

    if session_folders:
        for session_folder in session_folders:
            eeg_paths = [
                os.path.join(sub_folder_path, session_folder, subfolder)
                for subfolder in eeg_fold_keywords
                if os.path.exists(os.path.join(sub_folder_path, session_folder, subfolder))
            ]

            if not eeg_paths:
                print(f"No EEG folder found for session: {session_folder}")
                continue

            for session_path in eeg_paths:
                eeg_files = [f for f in os.listdir(session_path) if f.endswith((".fif", ".edf", ".set", ".eeg"))]
                json_files = [f for f in os.listdir(session_path) if f.endswith(".json")]
                process_subject(session_path, eeg_files, json_files, save_dir_full, sub_folder, session_folder)

    else:
        eeg_paths = [
            os.path.join(sub_folder_path, subfolder)
            for subfolder in eeg_fold_keywords
            if os.path.exists(os.path.join(sub_folder_path, subfolder))
        ]

        if not eeg_paths:
            print(f"No EEG or RSEEG folder found in {sub_folder_path}")
            return

        for session_path in eeg_paths:
            eeg_files = [f for f in os.listdir(session_path) if f.endswith((".fif", ".edf", ".set", ".eeg"))]
            json_files = [f for f in os.listdir(session_path) if f.endswith(".json")]
            process_subject(session_path, eeg_files, json_files, save_dir_full, sub_folder, None)


def process_dataset(data_dir, save_dir):
    """Run PREP on every subject folder (sub-* or S###) of a dataset."""
    save_dir_full = os.path.join(data_dir, save_dir)
    os.makedirs(save_dir_full, exist_ok=True)

    s_pattern = re.compile(r'^S\d{3}$')
    patients = [
        item
        for item in os.listdir(data_dir)
        if item.startswith("sub-") and os.path.isdir(os.path.join(data_dir, item)) or s_pattern.fullmatch(item) and os.path.isdir(os.path.join(data_dir, item))
    ]

    print(f"Total Patients: {len(patients)} in {data_dir}")

    for patient in patients:
        sub_folder_path = os.path.join(data_dir, patient)
        print(f"Processing patient: {patient}")
        process_subject_folder(sub_folder_path, save_dir_full, patient)


def main():
    parser = argparse.ArgumentParser(description="PREP preprocessing of a resting-state EEG dataset")
    parser.add_argument('--data_dir', required=True, help="Dataset folder containing the subject folders")
    parser.add_argument('--save_dir', default='PREP_v2', help="Output folder, created inside --data_dir")
    args = parser.parse_args()
    process_dataset(args.data_dir, args.save_dir)


if __name__ == "__main__":
    main()
