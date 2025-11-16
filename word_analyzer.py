import requests
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Iterable, DefaultDict, Set
import functools
from stop_words import STOP_WORDS  # Import from the new file


def map_function(text_chunk: str, stop_words: Set[str]) -> List[Tuple[str, int]]:
    """
    Cleans a chunk of text, splits it into words, filters stop words,
    and returns a list of (word, 1) tuples.
    """
    words = re.findall(r'\b\w+\b', text_chunk.lower())
    return [(word, 1) for word in words if word not in stop_words]


def shuffle_function(mapped_data: Iterable[List[Tuple[str, int]]]) -> DefaultDict[str, List[int]]:
    """
    Groups the mapped (word, 1) tuples by word.
    Input: [[('hello', 1), ('world', 1)], [('hello', 1), ('python', 1)]]
    Output: {'hello': [1, 1], 'world': [1], 'python': [1]}
    """
    shuffled_data = defaultdict(list)
    for word_list in mapped_data:
        for word, count in word_list:
            shuffled_data[word].append(count)
    return shuffled_data


def reduce_function(item: Tuple[str, List[int]]) -> Tuple[str, int]:
    """
    Sums the counts for a single word.
    Input: ('hello', [1, 1])
    Output: ('hello', 2)
    """
    word, counts = item
    return (word, sum(counts))


def visualize_top_words(word_counts: List[Tuple[str, int]], top_n: int = 10):
    """
    Visualizes the top N most frequent words using a horizontal bar chart.
    """
    sorted_words = sorted(word_counts, key=lambda item: item[1], reverse=True)

    top_words = sorted_words[:top_n]

    if not top_words:
        print("No words found to visualize after filtering.")
        return

    words = [word for word, count in reversed(top_words)]
    counts = [count for word, count in reversed(top_words)]

    plt.figure(figsize=(10, 6))
    plt.barh(words, counts, color='skyblue')
    plt.xlabel('Frequency')
    plt.ylabel('Words')
    plt.title(f'Top {top_n} Most Frequent Words')

    plt.tight_layout()

    print(f"Displaying plot for top {top_n} words...")
    plt.show()


def get_url_from_user() -> str:
    """
    Presents a menu to the user to either enter a custom URL
    or choose from a list of default options.
    """
    DEFAULT_URLS = {
        '1': ("Sherlock Holmes", "https://www.gutenberg.org/files/1661/1661-0.txt"),
        '2': ("Dracula", "https://www.gutenberg.org/files/345/345-0.txt"),
        '3': ("Frankenstein", "https://www.gutenberg.org/files/84/84-0.txt"),
        '4': ("Declaration of Independence",
              "https://serc.carleton.edu/download/files/193011/plain_text_version_declaration_inde.txt"),
        '5': ("Short Test File", "https://example-files.online-convert.com/document/txt/example.txt")
    }

    print("--- Select Text Source ---")
    print("  1: Enter your own URL")
    print("  2: Choose from a default list")

    source_choice = ""
    while source_choice not in ('1', '2'):
        source_choice = input("Enter 1 or 2: ").strip()

    if source_choice == '1':
        return input("Please paste your URL (must be a .txt file): ").strip()

    if source_choice == '2':
        print("\nPlease select a default text:")
        for key, (name, _) in DEFAULT_URLS.items():
            print(f"  {key}: {name}")

        default_choice = ""
        while default_choice not in DEFAULT_URLS:
            default_choice = input(f"Enter a number (1-{len(DEFAULT_URLS)}): ").strip()

        return DEFAULT_URLS[default_choice][1]

    return ""


def main():
    """
    Main function to fetch text, run MapReduce, and visualize results.
    """

    url = get_url_from_user()
    if not url:
        print("No valid URL selected. Exiting.")
        return

    print("\n--- Select Analysis Mode ---")
    print("  1: All words")
    print("  2: Meaningful words only (removes common stop words)")
    mode = ""
    while mode not in ('1', '2'):
        mode = input("Enter 1 or 2: ").strip()

    stop_words_set = set()
    if mode == '2':
        stop_words_set = STOP_WORDS
        print("Running analysis in 'Meaningful words' mode.")
    else:
        print("Running analysis in 'All words' mode.")

    print(f"\nFetching text from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        text = response.text
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return

    text_chunks = text.splitlines()
    print(f"Text fetched and split into {len(text_chunks)} chunks.")

    mapped_data = []
    reduced_data = []

    mapper = functools.partial(map_function, stop_words=stop_words_set)

    with ThreadPoolExecutor() as executor:
        print("Starting Map phase...")
        map_results = list(executor.map(mapper, text_chunks))
        mapped_data.extend(map_results)
        print("Map phase complete.")

        print("Starting Shuffle phase...")
        shuffled_data = shuffle_function(mapped_data)
        print("Shuffle phase complete.")

        print("Starting Reduce phase...")
        reduce_results = list(executor.map(reduce_function, shuffled_data.items()))
        reduced_data.extend(reduce_results)
        print("Reduce phase complete.")

    print("MapReduce finished. Preparing visualization...")
    if reduced_data:
        visualize_top_words(reduced_data, top_n=10)
    else:
        print("No words found to visualize.")


if __name__ == "__main__":
    main()