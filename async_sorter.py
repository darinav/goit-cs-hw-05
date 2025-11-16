"""
Async File Sorter

This script asynchronously copies all files from a specified source directory
into a destination directory, sorting them into subfolders named after
their file extensions.

It is run from the command line and requires two arguments:
  --source (-s): The path to the source folder.
  --output (-o): The path to the destination folder.

Example:
  python async_sorter.py -s /path/to/source -o /path/to/output
"""

import asyncio
import argparse
import logging
import shutil
from pathlib import Path
from typing import List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("file_sorter.log"),
        logging.StreamHandler()
    ]
)


async def copy_file(file_path: Path, output_dir: Path) -> None:
    """
    Asynchronously copies a single file to a destination subdirectory
    named after its extension using a thread.
    """
    try:
        extension = file_path.suffix.lower().lstrip('.')
        if not extension:
            extension = "no_extension"

        target_dir = output_dir / extension

        await asyncio.to_thread(target_dir.mkdir, parents=True, exist_ok=True)

        target_file = target_dir / file_path.name

        await asyncio.to_thread(shutil.copyfile, file_path, target_file)

        logging.info(f"Copied: {file_path} -> {target_file}")

    except Exception as e:
        logging.error(f"Failed to copy {file_path}: {e}")


async def read_folder(source_dir: Path, output_dir: Path) -> None:
    """
    Recursively scans the source directory for all files and creates
    a concurrent copy task for each one.
    """
    if not await asyncio.to_thread(source_dir.is_dir):
        logging.critical(
            f"Error: Source path '{source_dir}' is not a valid directory."
        )
        return

    logging.info(f"Scanning source directory: {source_dir}")
    tasks: List[asyncio.Task] = []

    try:
        file_list = await asyncio.to_thread(list, source_dir.rglob('*'))

        for item in file_list:
            if await asyncio.to_thread(item.is_file):
                task = asyncio.create_task(copy_file(item, output_dir))
                tasks.append(task)

    except Exception as e:
        logging.error(f"Error while scanning directory {source_dir}: {e}")
        return

    if not tasks:
        logging.info(f"No files found to process in {source_dir}.")
        return

    logging.info(f"Found {len(tasks)} files. Starting asynchronous copy...")

    await asyncio.gather(*tasks)

    logging.info(f"File sorting complete. Output is in {output_dir}")


async def main() -> None:
    """
    Parses command-line arguments and starts the sorting process.
    """
    parser = argparse.ArgumentParser(
        description="Asynchronously sort files by extension."
    )

    parser.add_argument(
        "-s", "--source",
        type=Path,
        required=True,
        help="The source folder path to read files from."
    )

    parser.add_argument(
        "-o", "--output",
        type=Path,
        required=True,
        help="The destination folder to sort files into."
    )

    args = parser.parse_args()
    await read_folder(args.source, args.output)


if __name__ == "__main__":
    asyncio.run(main())