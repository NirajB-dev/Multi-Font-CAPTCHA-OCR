#!/usr/bin/env python3

import argparse
import time
import requests
import os


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("shortname", help="Your TCD shortname")
    parser.add_argument("output_directory", help="Directory to put downloaded images in")
    args = parser.parse_args()
    URL = "http://cs7ns1.scss.tcd.ie"
    params = {
        "shortname": args.shortname,
    }

    filenames = None

    retry_file_list = 0
    while True:
        try:
            response = requests.get(URL, params=params)
            response.raise_for_status()
            filenames = response.text
            break
        except BaseException:
            print(f"Filelist timeout: {retry_file_list}")
            time.sleep(1)
            retry_file_list += 1
    MAX_TIMEOUT = 90

    if not os.path.exists(args.output_directory):
        os.makedirs(args.output_directory)
    timeout = 0.1
    i = 0
    lines = filenames.splitlines()
    for line in lines:
        print(f"Downloading {i}/{len(lines)}")
        line = line.strip()
        attempt = -1
        while True:
            attempt += 1
            print(f"{line} : {attempt}")
            try:
                if os.stat(line).st_size == 0:
                    raise Exception("empty file found")
                break
            except BaseException:
                try:
                    params["myfilename"] = line
                    response = requests.get(URL, params=params)
                    print(f"GET {response.url} -- {response.status_code}")
                    response.raise_for_status()
                    with open(args.output_directory + "/" + line, "wb") as out_file:
                        out_file.write(response.content)
                        break
                except BaseException:
                    timeout = min(MAX_TIMEOUT, timeout * 1.5)
                    print(f"Waiting for {timeout} seconds")
                    time.sleep(timeout)
        timeout = 0.1
        i += 1


if __name__ == "__main__":
    start = time.time()
    main()
    end = time.time()
    with open('time-get-files.txt', 'w') as f:
        print(f"Get files took {end - start}", file=f)
