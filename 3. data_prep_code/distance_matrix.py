"""Build a updown river-network distance matrix for each basin."""

import geopandas as gpd
import pandas as pd
import os
import numpy as np
import gc
import logging
from tqdm import tqdm
import psutil
import time
import traceback
from threading import Thread
import concurrent.futures
from functools import partial

# Data path configuration
BASE_DIR = r"G:\eu_monthly\eu_monthly_lev03_basin"
RIVER_SHP_NAME = 'major_rivers.shp'      # river file inside each basin folder

# set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("distance_matrix_process.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def geodataframe_to_dict(gdf):
    """Convert a GeoDataFrame to a dict for faster access"""
    result_dict = {}
    for index, row in gdf.iterrows():
        hyriv_id = row['HYRIV_ID']
        next_down = row['NEXT_DOWN']
        length_km = row['LENGTH_KM']
        result_dict[hyriv_id] = {'NEXT_DOWN': next_down, 'LENGTH_KM': length_km}
    return result_dict


def find_downstream_distances(start_id, river_dict):
    """Distances from a start reach to every downstream reach"""
    distances = {}
    current = start_id
    cumulative_distance = 0

    while True:
        next_id = river_dict.get(current, {}).get('NEXT_DOWN')

        if next_id not in river_dict or next_id == 0:
            break

        # add the distance to the next reach
        cumulative_distance += river_dict[next_id]['LENGTH_KM']
        distances[next_id] = cumulative_distance

        current = next_id

    return distances


def process_chunk_optimized(chunk_start, chunk_end, river_ids, all_distances):
    """Process one chunk of the distance matrix"""
    chunk_size = chunk_end - chunk_start
    matrix_size = len(river_ids)

    # build the chunk matrix, filled with infinity by default
    chunk_matrix = np.full((chunk_size, matrix_size), np.inf, dtype=np.float32)

    for local_i in range(chunk_size):
        global_i = chunk_start + local_i
        start_id = river_ids[global_i]

        # distance to itself is 0
        chunk_matrix[local_i, global_i] = 0

        # downstream distances (positive values)
        downstream_distances = all_distances.get(start_id, {})
        if downstream_distances:
            for target_id, distance in downstream_distances.items():
                target_indices = np.where(river_ids == target_id)[0]
                if len(target_indices) > 0:
                    j = target_indices[0]
                    chunk_matrix[local_i, j] = distance

        # upstream distances (negative values)
        for other_id, other_distances in all_distances.items():
            if start_id in other_distances:
                other_indices = np.where(river_ids == other_id)[0]
                if len(other_indices) > 0:
                    j = other_indices[0]
                    chunk_matrix[local_i, j] = -other_distances[start_id]

    return chunk_start, chunk_matrix


def save_distance_matrices(dis_matrix, river_ids, npz_path):
    """Save the distance matrix in three formats"""
    try:
        logger.info("Building the three distance matrix formats...")

        # Full matrix (updown): keep the original values
        updown = dis_matrix.copy()

        # Downstream matrix: set upstream distances (negative values) to infinity
        downstream = dis_matrix.copy()
        downstream[downstream < 0] = np.inf

        # Upstream matrix: set positive distances to infinity, flip negatives to positive
        upstream = dis_matrix.copy()
        upstream[upstream > 0] = np.inf
        upstream[upstream < 0] = -upstream[upstream < 0]

        # save all matrices
        logger.info("Saving distance matrices to NPZ...")
        start_save_time = time.time()

        np.savez_compressed(npz_path,
                            rowcolnames=river_ids.astype('<U10'),
                            downstream=downstream.astype(np.float32),
                            upstream=upstream.astype(np.float32),
                            updown=updown.astype(np.float32))

        end_save_time = time.time()
        save_time = end_save_time - start_save_time
        file_size_mb = os.path.getsize(npz_path) / (1024 ** 2)

        logger.info(f"NPZ written in {save_time:.2f}s, file size: {file_size_mb:.2f}MB")

        return save_time, file_size_mb

    except Exception as e:
        logger.error(f"Failed to save distance matrices: {str(e)}")
        raise


def process_basin_folder_optimized(basin_folder_path):
    """Process a basin folder with the full 32G memory budget"""
    try:
        mem_info = psutil.virtual_memory()
        logger.info(f"Processing: {basin_folder_path}, current memory usage: {mem_info.percent}%")

        # read the river data
        river_shp = os.path.join(basin_folder_path, RIVER_SHP_NAME)
        if not os.path.exists(river_shp):
            logger.warning(f"River file not found: {river_shp}")
            return {"status": "error", "message": f"River file not found: {river_shp}"}

        rivers = gpd.read_file(river_shp)

        # check the required columns
        required_cols = ['HYRIV_ID', 'NEXT_DOWN', 'LENGTH_KM']
        missing_cols = [col for col in required_cols if col not in rivers.columns]
        if missing_cols:
            logger.error(f"Missing required columns: {missing_cols}")
            return {"status": "error", "message": f"Missing required columns: {missing_cols}"}

        river_ids = rivers['HYRIV_ID'].values.copy()
        matrix_size = len(river_ids)
        logger.info(f"Reach count: {matrix_size}")

        # estimate the memory requirement in GB
        estimated_memory_gb = (matrix_size ** 2 * 4) / (1024 ** 3)  # float32 takes 4 bytes
        logger.info(f"Estimated memory requirement: {estimated_memory_gb:.2f}GB")

        # convert the data to a dict
        river_dict = geodataframe_to_dict(rivers)
        del rivers
        gc.collect()

        # save in NPZ format
        npz_path = os.path.join(basin_folder_path, 'distance_matrix_major.npz')

        # pick a strategy for the 32G memory budget
        available_memory_gb = 25  # conservative estimate, leave some memory for the system

        if estimated_memory_gb <= available_memory_gb and matrix_size <= 1000:
            # process directly in memory
            logger.info("Processing directly in memory (using the full 32G budget)")
            return process_basin_direct_memory(basin_folder_path, river_dict, river_ids, npz_path)
        else:
            # use chunked processing for large matrices
            logger.info("Using chunked processing")
            return process_basin_chunked(basin_folder_path, river_dict, river_ids, npz_path)

    except Exception as e:
        error_msg = f"Error processing {basin_folder_path}: {str(e)}\n{traceback.format_exc()}"
        logger.error(error_msg)
        return {"status": "error", "message": f"Processing failed: {str(e)}"}


def process_basin_direct_memory(basin_folder_path, river_dict, river_ids, npz_path):
    """Build the matrix in memory and save it as NPZ (three matrices)"""
    try:
        matrix_size = len(river_ids)

        # build the distance matrix, filled with infinity by default
        logger.info("Creating the distance matrix...")
        dis_matrix = np.full((matrix_size, matrix_size), np.inf, dtype=np.float32)

        # precompute every downstream distance
        logger.info("Precomputing all downstream distances...")
        all_distances = {}
        for start_id in tqdm(river_ids, desc="Precomputing distances"):
            all_distances[start_id] = find_downstream_distances(start_id, river_dict)

        # fill the distance matrix in parallel with a thread pool
        logger.info("Computing the distance matrix in parallel...")
        num_threads = min(12, os.cpu_count())  # more threads
        chunk_size = max(500, matrix_size // num_threads)  # larger chunks

        logger.info(f"Using {num_threads} threads, chunk size: {chunk_size}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = []

            for i in range(0, matrix_size, chunk_size):
                end_i = min(i + chunk_size, matrix_size)
                logger.info(f"Submitting chunk: rows {i}-{end_i - 1} ({end_i - i} rows)")
                future = executor.submit(process_chunk_optimized,
                                         i, end_i, river_ids, all_distances)
                futures.append(future)

            # collect the results
            completed_chunks = 0
            for future in concurrent.futures.as_completed(futures):
                chunk_start, chunk_matrix = future.result()
                chunk_end = chunk_start + chunk_matrix.shape[0]
                dis_matrix[chunk_start:chunk_end, :] = chunk_matrix
                completed_chunks += 1
                logger.info(f"Finished chunk {completed_chunks}/{len(futures)}: rows {chunk_start}-{chunk_end - 1}")

        # save the distance matrix in three formats
        save_time, file_size_mb = save_distance_matrices(dis_matrix, river_ids, npz_path)

        del dis_matrix, all_distances
        gc.collect()

        return {
            "status": "success",
            "message": f"Processed {basin_folder_path}, file size: {file_size_mb:.2f}MB",
            "matrix_size": matrix_size,
            "save_time": save_time,
            "file_size_mb": file_size_mb
        }

    except Exception as e:
        error_msg = f"In-memory processing failed: {str(e)}\n{traceback.format_exc()}"
        logger.error(error_msg)
        return {"status": "error", "message": f"In-memory processing failed: {str(e)}"}


def process_basin_chunked(basin_folder_path, river_dict, river_ids, npz_path):
    """Process a large matrix in chunks and save it as NPZ"""
    try:
        matrix_size = len(river_ids)
        logger.info(f"Chunked processing of a large matrix ({matrix_size}x{matrix_size})")

        # precompute every downstream distance
        logger.info("Precomputing all downstream distances...")
        all_distances = {}

        batch_size = 3000  # larger batches
        for i in range(0, matrix_size, batch_size):
            end_i = min(i + batch_size, matrix_size)
            batch_ids = river_ids[i:end_i]

            for river_id in tqdm(batch_ids, desc=f"Precomputing distances, batch {i // batch_size + 1}"):
                all_distances[river_id] = find_downstream_distances(river_id, river_dict)

            if i % (batch_size * 10) == 0:
                gc.collect()

        # compute the chunk size
        available_memory_gb = psutil.virtual_memory().available / (1024 ** 3)
        chunk_size = min(8000, int(np.sqrt(available_memory_gb * 0.9 * 1024 ** 3 / (4 * matrix_size))))
        chunk_size = max(3000, chunk_size)  # larger minimum chunk

        logger.info(f"Chunk size: {chunk_size}")

        # build the full matrix if memory allows, otherwise use memory mapping
        try:
            # try to build the full matrix
            dis_matrix = np.full((matrix_size, matrix_size), np.inf, dtype=np.float32)
            use_full_matrix = True
            logger.info("Using the full-matrix mode")
        except MemoryError:
            # if memory is short, write the matrix block by block
            use_full_matrix = False
            logger.info("Not enough memory, using block-wise writing")

        if use_full_matrix:
            # full-matrix mode: compute in chunks, save once
            for i in range(0, matrix_size, chunk_size):
                end_i = min(i + chunk_size, matrix_size)
                logger.info(f"Processing block: rows {i}-{end_i - 1} ({end_i - i} rows)")

                _, chunk_matrix = process_chunk_optimized(i, end_i, river_ids, all_distances)
                dis_matrix[i:end_i, :] = chunk_matrix

                del chunk_matrix
                gc.collect()

            # save the distance matrix in three formats
            save_time, file_size_mb = save_distance_matrices(dis_matrix, river_ids, npz_path)

            del dis_matrix
        else:
            # block-wise mode: process each block and save incrementally
            logger.info("Using temporary storage for the matrix blocks...")
            temp_blocks = []

            for i in range(0, matrix_size, chunk_size):
                end_i = min(i + chunk_size, matrix_size)
                logger.info(f"Processing block: rows {i}-{end_i - 1} ({end_i - i} rows)")

                _, chunk_matrix = process_chunk_optimized(i, end_i, river_ids, all_distances)
                temp_blocks.append(chunk_matrix)

                gc.collect()

            # merge all blocks
            logger.info("Merging all matrix blocks...")
            dis_matrix = np.vstack(temp_blocks)
            del temp_blocks
            gc.collect()

            # save the distance matrix in three formats
            save_time, file_size_mb = save_distance_matrices(dis_matrix, river_ids, npz_path)

            del dis_matrix

        gc.collect()

        return {
            "status": "success",
            "message": f"Processed large basin {basin_folder_path}, file size: {file_size_mb:.2f}MB",
            "matrix_size": matrix_size,
            "save_time": save_time,
            "file_size_mb": file_size_mb
        }

    except Exception as e:
        error_msg = f"Chunked processing failed: {str(e)}\n{traceback.format_exc()}"
        logger.error(error_msg)
        return {"status": "error", "message": f"Chunked processing failed: {str(e)}"}


def load_distance_matrices(npz_path):
    """Load the distance matrices from an NPZ file"""
    try:
        data = np.load(npz_path)
        return {
            'river_ids': data['rowcolnames'],
            'downstream': data['downstream'],  # downstream distances only
            'upstream': data['upstream'],  # upstream distances only
            'updown': data['updown']  # full distances (upstream and downstream)
        }
    except Exception as e:
        logger.error(f"Failed to load the NPZ file: {str(e)}")
        return None


def process_all_basins():
    """Process every basin's river distance matrix (each basin folder is named after its basin id)"""
    logger.info("Processing the river distance matrices for all basins...")

    # Collect all basin paths to process
    all_basin_paths = []
    if not os.path.isdir(BASE_DIR):
        logger.error(f"Directory not found: {BASE_DIR}")
        return

    for name in sorted(os.listdir(BASE_DIR)):
        basin_path = os.path.join(BASE_DIR, name)
        if not os.path.isdir(basin_path):
            continue
        # only keep basin folders that contain a river file
        if not os.path.exists(os.path.join(basin_path, RIVER_SHP_NAME)):
            continue
        all_basin_paths.append((basin_path, name))

    logger.info(f"Found {len(all_basin_paths)} basins to process")

    # summary counters
    total_processed = 0
    total_success = 0
    error_basins = []
    large_basins = []
    memory_error_basins = []
    total_file_size_mb = 0
    total_save_time = 0

    # process the basins one after another
    for basin_path, label in tqdm(all_basin_paths, desc="Processing basins"):
        try:
            start_time = time.time()
            result = process_basin_folder_optimized(basin_path)
            end_time = time.time()

            processing_time = end_time - start_time

            if result["status"] == "success":
                total_success += 1
                matrix_size = result.get("matrix_size", 0)
                file_size = result.get("file_size_mb", 0)
                save_time = result.get("save_time", 0)

                total_file_size_mb += file_size
                total_save_time += save_time

                logger.info(
                    f"{label}: success (size: {matrix_size}, file: {file_size:.1f}MB, time: {processing_time:.1f}s)")

                if matrix_size > 8000:
                    large_basins.append(f"{label} (size: {matrix_size}, file: {file_size:.1f}MB)")
            else:
                if "memory" in result["message"]:
                    memory_error_basins.append(f"{label}: {result['message']}")
                else:
                    error_basins.append(f"{label}: {result['message']}")
                logger.error(f"{label}: failed, {result['message']}")

        except Exception as e:
            error_msg = f"{label}: processing error, {str(e)}"
            logger.error(error_msg)
            error_basins.append(error_msg)

        total_processed += 1

        # run a memory cleanup every 3 basins
        if total_processed % 3 == 0:
            gc.collect()
            mem_info = psutil.virtual_memory()
            logger.info(f"Processed {total_processed}/{len(all_basin_paths)} basins, memory usage: {mem_info.percent}%")

    # print the processing summary
    logger.info("=" * 80)
    logger.info("Processing summary:")
    logger.info(f"Basins processed: {total_processed}")
    logger.info(f"Succeeded: {total_success}")
    logger.info(f"Large basins (>8000 reaches): {len(large_basins)}")
    logger.info(f"Failed on the memory limit: {len(memory_error_basins)}")
    logger.info(f"Other errors: {len(error_basins)}")
    logger.info(f"Total file size: {total_file_size_mb:.1f}MB ({total_file_size_mb / 1024:.2f}GB)")
    logger.info(f"Total save time: {total_save_time:.1f}s")

    # list the large basins
    if large_basins:
        logger.info("\n" + "=" * 80)
        logger.info("Large basins:")
        logger.info("=" * 80)
        for basin in large_basins:
            logger.info(f"  {basin}")

    # list the basins that hit the memory limit
    if memory_error_basins:
        logger.info("\n" + "=" * 80)
        logger.info("Basins skipped because of the memory limit:")
        logger.info("=" * 80)
        for basin in memory_error_basins:
            logger.info(f"  {basin}")

    # list the other errors
    if error_basins:
        logger.info("\n" + "=" * 80)
        logger.info("Basins with other errors:")
        logger.info("=" * 80)
        for error in error_basins:
            logger.info(f"  {error}")

    # write the detailed results to a file
    summary_file = "processing_summary_final.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("Basin processing summary\n")
        f.write("=" * 80 + "\n")
        f.write(f"Basins processed: {total_processed}\n")
        f.write(f"Succeeded: {total_success}\n")
        f.write(f"Large basins (>8000 reaches): {len(large_basins)}\n")
        f.write(f"Failed on the memory limit: {len(memory_error_basins)}\n")
        f.write(f"Other errors: {len(error_basins)}\n")
        f.write(f"Total file size: {total_file_size_mb:.1f}MB ({total_file_size_mb / 1024:.2f}GB)\n")
        f.write(f"Total save time: {total_save_time:.1f}s\n\n")

        if large_basins:
            f.write("Large basins:\n")
            f.write("=" * 80 + "\n")
            for basin in large_basins:
                f.write(f"  {basin}\n")

        if memory_error_basins:
            f.write("\nBasins skipped because of the memory limit:\n")
            f.write("=" * 80 + "\n")
            for basin in memory_error_basins:
                f.write(f"  {basin}\n")

        if error_basins:
            f.write("\nBasins with other errors:\n")
            f.write("=" * 80 + "\n")
            for error in error_basins:
                f.write(f"  {error}\n")

    logger.info(f"\nDetailed results saved to: {summary_file}")
    logger.info("All done!")


# run the processing
process_all_basins()
