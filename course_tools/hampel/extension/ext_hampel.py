# import cython
# cimport numpy as np
import numpy as np

# @cython.boundscheck(False)
# @cython.wraparound(False)
# @cython.cdivision(True)
def _hampel( data,  window_size,  n_sigma):
    """
    Applies the Hampel filter to a 1-dimensional numpy array for outlier detection.

    This function replaces outliers in the input data with the median value within a moving window.

    Parameters:
        data (numpy.ndarray): The input 1-dimensional numpy array to be filtered.
        window_size (int, optional): The size of the moving window for outlier detection.
        n_sigma (float, optional): The number of standard deviations for outlier detection.

    Returns:
        Tuple[numpy.ndarray, List[int], numpy.ndarray, numpy.ndarray]: A tuple containing:
            - Filtered data (numpy.ndarray): A copy of the input data with outliers replaced by median values within the specified window.
            - Indices of outliers (List[int]): A list of indices where outliers were found.
            - Local medians (numpy.ndarray): An array containing local median values for each element of the input data.
            - Estimated standard deviations (numpy.ndarray): An array containing estimated standard deviations for each element of the input data.
    """
    # cdef:
    #     int i, j, window_length
    #     np.ndarray[np.float32_t, ndim=1] window
    #     float median, median_absolute_deviation, threshold

    data_len = data.shape[0]
    filtered_data = data.copy()
    half_window = window_size // 2

    # Preallocate memory for threshold and outlier_indices arrays
    # thresholds = np.empty(data_len, dtype=np.float32)
    thresholds = np.zeros(data_len, dtype=np.float32)
    outlier_indices = np.zeros(data_len, dtype=np.int32)
    median_absolute_deviations = np.zeros(data_len, dtype=np.float32)
    medians = np.zeros(data_len, dtype=np.float32)

    num_outliers = 0
    # print(f"\t test Run in _hampel: \t  window_size is: {window_size} \t data_len={data_len}\t data.shape={data.shape}")

    for i in range(half_window, data_len - half_window):
        window = data[i - half_window: i + half_window + 1].copy()
        window_length = len(window)
        median = np.median(window)
        # print(f"\t  _hampel: \ttest:{i}  type window is: {window.dtype} \t window={window}\t median={median}")

        for j in range(window_length):
            window[j] = np.abs(window[j] - median)

        median_absolute_deviation = np.median(window)
        threshold = n_sigma * 1.4826 * median_absolute_deviation
        thresholds[i] = threshold
        median_absolute_deviations[i] = median_absolute_deviation
        medians[i] = median
        # print(f'threshold={threshold}, median={median}')

        if abs(data[i] - median) > threshold:
            filtered_data[i] = median
            # print("\t fliter:   filtered_data[%d"% i, "]= %.3f" % filtered_data[i],  " \t raw data: %.3f" % data[i],
            #       " median: %.3f" % median, " threshold: %.3f" % threshold)
            outlier_indices[num_outliers] = i
            num_outliers += 1

    # Trim the outlier_indices array to its actual size
    outlier_indices = outlier_indices[:num_outliers]

    # print(f"____ \t thresholds={thresholds} \n____\tmedians={medians}")

    return (
        filtered_data,
        outlier_indices,
        medians,
        median_absolute_deviations,
        thresholds
    )

def champel(data,  window_size,  n_sigma):
    return _hampel(data, window_size, n_sigma)
