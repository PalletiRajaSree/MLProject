import logger
import logging
import os
import sys
log_file=os.path.join(os.getcwd(),"logs","running_logs.log")
os.makedirs(os.path.dirname(log_file),exist_ok=True)
logging.basicConfig(filename=log_file, level=logging.INFO)

if __name__=="__main__":
    try:
        logging.info("Starting the logging module")
        a=1/0
    except Exception as e:
        logging.info("Exception occured",exc_info=True)
