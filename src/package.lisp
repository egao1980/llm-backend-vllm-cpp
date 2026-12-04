(defpackage #:llm-backend-vllm-cpp
  (:use #:cl #:llm-protocol)
  (:nicknames #:stack-llm-vllm-cpp)
  (:export #:vllm-cpp-backend
           #:make-vllm-cpp-backend
           #:use-vllm-cpp-backend
           #:vllm-cpp-model-path
           #:vllm-cpp-device
           #:vllm-cpp-engine
           #:ensure-vllm-cpp-engine
           #:close-vllm-cpp-backend
           #:vllm-cpp-load-options
           #:*chat-fn*
           #:*chat-stream-fn*
           #:*embed-fn*))

(in-package #:llm-backend-vllm-cpp)
