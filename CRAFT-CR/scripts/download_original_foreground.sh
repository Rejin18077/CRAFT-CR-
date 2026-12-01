#!/bin/bash
# Explicit opt-in to very large downloads, in the invoking terminal. Does not extract.
set -euo pipefail
if [[ "${DOWNLOAD_DATA:-False}" != "True" ]]; then
  printf 'Large download disabled. Set DOWNLOAD_DATA=True explicitly to download official SEN12MS-CR archives.\n' >&2
  exit 2
fi
if [[ $# -ne 1 ]]; then printf 'Usage: DOWNLOAD_DATA=True %s /path/to/archive-directory\n' "$0" >&2; exit 2; fi
archive_dir="$1"
mkdir -p "$archive_dir"
printf 'Downloading 12 large source archives. Check your storage quota; this may take hours or days. No files are extracted.\n'
for season in ROIs1158_spring ROIs1868_summer ROIs1970_fall ROIs2017_winter; do
  for modality in s1 s2 s2_cloudy; do
    name="${season}_${modality}.tar.gz"
    # Public credentials published on the official SEN12MS-CR dataset page.
    url="ftp://m1554803:m1554803@dataserv.ub.tum.de/${name}"
    if [[ -f "$archive_dir/$name" ]]; then
      printf 'Already present, left untouched (verify separately): %s\n' "$name"
      continue
    fi
    printf 'Downloading %s\n' "$name"
    curl --fail --location --retry 3 --continue-at - --output "$archive_dir/$name.part" "$url"
    gzip -t "$archive_dir/$name.part"
    mv "$archive_dir/$name.part" "$archive_dir/$name"
    sha256sum "$archive_dir/$name" > "$archive_dir/$name.sha256"
  done
done
printf 'Downloads finished. Hashes record the received bytes; they do not verify the provider without official reference hashes.\n'
