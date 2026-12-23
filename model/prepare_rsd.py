"""Prepare the pinned RSD-YOLO release without renaming its published classes."""
import argparse
import csv
import json
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
import yaml
from config import ROOT, DATASET_PROFILE
from model.dataset import audit_dataset, IMAGE_SUFFIXES
from model.predict import sha256


def extract_checked(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            target = (destination / item.filename).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError('Unsafe archive path. Extraction stopped.')
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Archive symlinks are not accepted.')
        source.extractall(destination)


def prepare_rsd(archive, destination, profile=None):
    profile = profile or json.loads(DATASET_PROFILE.read_text())
    archive, destination = Path(archive).resolve(), Path(destination).resolve()
    if not archive.is_file():
        raise ValueError(f'Dataset ZIP not found: {archive}. See dataset/README.md.')
    digest = sha256(archive)
    if digest != profile['archive_sha256']:
        raise ValueError('The ZIP checksum does not match the pinned RSD-YOLO v1.0.0 release. Download the dataset asset listed in dataset/README.md, not a source-code ZIP or the previous dataset.')
    if destination.exists() and any(destination.iterdir()):
        report = destination / 'preparation.json'
        if report.is_file():
            saved = json.loads(report.read_text())
            if saved.get('archive_sha256') == digest and saved.get('preparation_version') == profile['preparation_version']:
                print('Existing prepared data found; checking it again before reuse.', flush=True)
                checked = audit_dataset(destination / 'data.yaml')
                if checked['passed'] and checked['signature'] == saved.get('prepared_signature'):
                    (destination / 'audit.json').write_text(json.dumps(checked, indent=2))
                    return destination / 'data.yaml'
        raise ValueError('Prepared destination contains different, changed, or incomplete data. Choose a new destination; original files will not be deleted.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='rsd-source-', dir=str(destination.parent)) as temp:
        raw = Path(temp)
        print('Extracting the verified RSD-YOLO archive...', flush=True)
        extract_checked(archive, raw)
        configs = list(raw.rglob('data.yaml'))
        if len(configs) != 1:
            raise ValueError('Expected exactly one publisher data.yaml in this release.')
        source_root = configs[0].parent
        published = yaml.safe_load(configs[0].read_text())
        if published.get('names') != profile['names'] or published.get('nc') != len(profile['names']):
            raise ValueError('Publisher class IDs/names differ from the documented release. No class names were assigned or guessed.')
        # Replace only the publisher's machine-specific paths for the source audit.
        source_config = {'path': str(source_root), 'train': 'images/train', 'val': 'images/val',
                         'test': 'images/test', 'names': published['names']}
        local_config = source_root / 'railguard-audit.yaml'
        local_config.write_text(yaml.safe_dump(source_config, sort_keys=False))
        print('Checking every source image and annotation...', flush=True)
        original = audit_dataset(local_config)
        allowed = ('Possible cross-split near duplicate', 'Cross-split identical file', 'Cross-split identical pixels')
        structural_errors = [error for error in original['errors'] if not error.startswith(allowed)]
        if structural_errors:
            raise ValueError('Source annotation/image audit failed:\n' + '\n'.join(structural_errors[:10]))
        if original['total_images'] != profile['image_count']:
            raise ValueError('Actual image count differs from the pinned release.')
        files = []
        for split in ['train', 'val', 'test']:
            for image in sorted((source_root / 'images' / split).rglob('*')):
                if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                    files.append((image, split))
        parent = list(range(len(files)))
        lookup = {str(image): i for i, (image, _) in enumerate(files)}

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        # Connected similarity groups include transitive matches, not only isolated pairs.
        for pair in original['exact_duplicates'] + original['near_duplicates']:
            left, right = find(lookup[pair['first']]), find(lookup[pair['second']])
            parent[max(left, right)] = min(left, right)
        members = defaultdict(list)
        for i in range(len(files)):
            members[find(i)].append(i)
        assignment, moves = {}, []
        for group, indices in sorted(members.items()):
            counts = Counter(files[i][1] for i in indices)
            # Keep each group in its majority publisher split; fixed tie order, no model scores.
            split = max(['train', 'val', 'test'], key=lambda value: counts[value])
            for i in indices:
                assignment[i] = (split, f'similarity-{group:05d}')
                if files[i][1] != split:
                    moves.append({'image': str(files[i][0].relative_to(source_root)),
                                  'from': files[i][1], 'to': split, 'reason': 'keep similarity component in one split'})
        destination.mkdir(parents=True, exist_ok=True)
        groups, manifest = [], []
        for i, (image, old_split) in enumerate(files):
            new_split, group = assignment[i]
            relative = image.relative_to(source_root / 'images' / old_split)
            label = (source_root / 'labels' / old_split / relative).with_suffix('.txt')
            # Include original split in a generated name to avoid filename collisions on regrouping.
            stem = f'{old_split}__{relative.stem}'
            target = destination / 'images' / new_split / (stem + image.suffix.lower())
            target_label = destination / 'labels' / new_split / (stem + '.txt')
            target.parent.mkdir(parents=True, exist_ok=True)
            target_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, target)
            shutil.copy2(label, target_label)
            groups.append([str(target.relative_to(destination)), group])
            manifest.append({'source_image': str(image.relative_to(source_root)),
                             'prepared_image': str(target.relative_to(destination)),
                             'image_sha256': sha256(image), 'label_sha256': sha256(label),
                             'source_split': old_split, 'prepared_split': new_split, 'similarity_group': group})
        with (destination / 'groups.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['image', 'group'])
            writer.writerows(groups)
        note = 'Class names and ID order copied unchanged from RSD-YOLO v1.0.0 data.yaml: 0=spalling, 1=wheel burn, 2=squat.'
        config = {'path': str(destination), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
                  'nc': len(profile['names']), 'names': profile['names'], 'dataset_id': profile['id'],
                  'label_semantics': 'publisher_supplied', 'class_name_note': note,
                  'source_sequence_metadata': False, 'group_basis': 'pixel/dHash similarity components'}
        (destination / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        metadata = destination / 'source_metadata'
        metadata.mkdir(exist_ok=True)
        for name in ['data.yaml', 'classes.txt', 'LICENSE.txt', 'README.md.txt', 'train.txt', 'val.txt', 'test.txt']:
            path = source_root / name
            if path.is_file():
                shutil.copy2(path, metadata / name)
        print('Auditing the prepared split...', flush=True)
        final = audit_dataset(destination / 'data.yaml')
        (destination / 'audit.json').write_text(json.dumps(final, indent=2))
        original_summary = {key: original[key] for key in ['names', 'total_images', 'splits', 'warnings']}
        report = {'dataset_id': profile['id'], 'archive_sha256': digest,
                  'preparation_version': profile['preparation_version'], 'names': profile['names'],
                  'source': profile['homepage'], 'license': profile['license'],
                  'source_audit': original_summary, 'source_cross_split_candidate_pairs': len(original['errors']),
                  'similarity_groups': len(members), 'moved_images': moves,
                  'prepared_splits': final['splits'], 'prepared_signature': final['signature'],
                  'image_count': final['total_images'], 'audit_passed': final['passed'],
                  'limitations': ['Original recording/site IDs are unavailable; complete sequence/site independence is unverified.',
                                 'dHash distance <=3 is a heuristic; it can miss transformed duplicates and group distinct similar images.',
                                 'Similarity regrouping is fixed before training; test metrics never influence these moves.',
                                 'Publisher names/annotations are used as supplied; this is not independent expert relabeling.']}
        (destination / 'preparation.json').write_text(json.dumps(report, indent=2))
        (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        if not final['passed']:
            raise ValueError('Prepared data audit failed:\n' + '\n'.join(final['errors'][:10]))
        print(json.dumps({'classes': profile['names'], 'images': final['total_images'],
                         'splits': {k: v['images'] for k, v in final['splits'].items()},
                         'moved_images': len(moves), 'audit_passed': final['passed']}, indent=2), flush=True)
    return destination / 'data.yaml'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--destination', type=Path, default=ROOT / 'dataset/rsd_yolo')
    args = parser.parse_args()
    try:
        print('Ready:', prepare_rsd(args.archive, args.destination))
    except (ValueError, OSError, zipfile.BadZipFile, yaml.YAMLError) as error:
        parser.exit(1, f'Dataset preparation stopped: {error}\n')


if __name__ == '__main__':
    main()
