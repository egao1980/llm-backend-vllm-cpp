(in-package #:llm-backend-vllm-cpp/tests)

(defun %ht (&rest kvs)
  (let ((h (make-hash-table :test 'equal)))
    (loop for (k v) on kvs by #'cddr
          unless (null v)
            do (setf (gethash k h) v))
    h))

(defun %thinking-off ()
  "chat_template_kwargs with enable_thinking false (stack-json writes NIL
as false)."
  (let ((h (make-hash-table :test 'equal)))
    (setf (gethash "enable_thinking" h) nil)
    h))

(defun %fake-chat (engine request-json)
  (declare (ignore engine))
  (let* ((body (stack-json:decode request-json))
         (msgs (gethash "messages" body))
         (last (elt msgs (1- (length msgs))))
         (tools (gethash "tools" body)))
    (stack-json:encode
     (%ht "model" (or (gethash "model" body) "local")
          "usage" (%ht "prompt_tokens" 3 "completion_tokens" 2 "total_tokens" 5)
          "choices"
          (vector (%ht "finish_reason" (if tools "tool_calls" "stop")
                       "message"
                       (%ht "role" "assistant"
                            "content" (if tools
                                          :null
                                          (format nil "ok:~a" (gethash "content" last)))
                            "tool_calls"
                            (when tools
                              (vector (%ht "id" "call_1"
                                           "type" "function"
                                           "function"
                                           (%ht "name" "sum"
                                                "arguments" "{\"a\":1}")))))))))))

(defun %fake-stream (engine request-json on-delta)
  (declare (ignore engine request-json))
  (funcall on-delta
           (stack-json:encode
            (%ht "choices" (vector (%ht "delta" (%ht "content" "ok")))))
           nil)
  (funcall on-delta "" t))

(defmacro %with-fake (&body body)
  `(let ((llm-backend-vllm-cpp:*chat-fn* #'%fake-chat)
         (llm-backend-vllm-cpp:*chat-stream-fn* #'%fake-stream))
     ,@body))

(defun %backend ()
  (llm-backend-vllm-cpp:make-vllm-cpp-backend
   :model-path "/models/fake"
   :engine :fake))

(deftest generate-mock
  (%with-fake
    (let* ((b (%backend))
           (r (llm-protocol:generate b "hi" :model "local")))
      (ok (equal "ok:hi" (llm-protocol:llm-response-text r)))
      (ok (equal "local" (llm-protocol:llm-response-model r)))
      (ok (eq :stop (llm-protocol:llm-response-finish-reason r)))
      (ok (= 5 (llm-protocol:llm-usage-total-tokens
                (llm-protocol:llm-response-usage r)))))))

(deftest settings-on-wire
  (let ((seen nil))
    (%with-fake
      (let ((llm-backend-vllm-cpp:*chat-fn*
              (lambda (engine json)
                (declare (ignore engine))
                (setf seen (stack-json:decode json))
                (%fake-chat :fake json))))
        (llm-protocol:generate
         (%backend) "hi"
         :settings '(:temperature 0 :max-tokens 16 :extra (:top-k 8 :min-p 0.05)))
        (ok (zerop (gethash "temperature" seen)))
        (ok (= 16 (gethash "max_tokens" seen)))
        (ok (= 8 (gethash "top_k" seen)))
        (ok (< (abs (- (gethash "min_p" seen) 0.05)) 1e-6))))))

(deftest tools-mock
  (%with-fake
    (let ((r (llm-protocol:generate
              (%backend) "add"
              :tools (list (llm-protocol:make-llm-tool :name "sum")))))
      (ok (eq :tool-use (llm-protocol:llm-response-finish-reason r)))
      (ok (equal "sum" (llm-protocol:llm-tool-call-part-name
                        (first (llm-protocol:llm-response-tool-calls r))))))))

(deftest stream-generate-mock
  (%with-fake
    (let* ((parts nil)
           (r (llm-protocol:stream-generate
               (%backend) "hi"
               :on-part (lambda (p) (push p parts)))))
      (ok (equal "ok" (llm-protocol:llm-response-text r)))
      (ok (llm-protocol:llm-text-part-p (first parts))))))

(defun %fake-stream-tools (engine request-json on-delta)
  (declare (ignore engine request-json))
  (funcall on-delta
           (stack-json:encode
            (%ht "choices"
                 (vector (%ht "delta"
                              (%ht "tool_calls"
                                   (vector (%ht "index" 0
                                                "id" "call_1"
                                                "type" "function"
                                                "function"
                                                (%ht "name" "sum"
                                                     "arguments" ""))))))))
           nil)
  (funcall on-delta
           (stack-json:encode
            (%ht "choices"
                 (vector (%ht "finish_reason" "tool_calls"
                              "delta"
                              (%ht "tool_calls"
                                   (vector (%ht "index" 0
                                                "function"
                                                (%ht "arguments" "{\"a\":1}"))))))))
           nil)
  (funcall on-delta "" t))

(deftest stream-generate-tools
  (let ((llm-backend-vllm-cpp:*chat-stream-fn* #'%fake-stream-tools))
    (let* ((seen nil)
           (r (llm-protocol:stream-generate
               (%backend) "add"
               :tools (list (llm-protocol:make-llm-tool :name "sum"))
               :on-part (lambda (p) (push p seen)))))
      (ok (eq :tool-use (llm-protocol:llm-response-finish-reason r)))
      (ok (equal "sum" (llm-protocol:llm-tool-call-part-name
                        (first (llm-protocol:llm-response-tool-calls r)))))
      (ok (equal "{\"a\":1}" (llm-protocol:llm-tool-call-part-arguments
                              (first (llm-protocol:llm-response-tool-calls r)))))
      (ok (find-if #'llm-protocol:llm-tool-call-part-p seen)))))

(deftest respond-falls-back-to-generate
  (%with-fake
    (let ((r (llm-protocol:respond (%backend) "hi")))
      (ok (equal "ok:hi" (llm-protocol:llm-response-text r)))
      (ok (llm-protocol:llm-message-item-p
           (first (llm-protocol:llm-response-items r)))))))

(deftest list-models
  (let ((models (llm-protocol:list-models (%backend))))
    (ok (equal "/models/fake" (llm-protocol:llm-model-info-id (first models))))
    (ok (equal "vllm.cpp" (llm-protocol:llm-model-info-owned-by (first models))))))

(deftest default-device-follows-vllm-cpp
  (let ((b (llm-backend-vllm-cpp:make-vllm-cpp-backend :model-path "/models/fake")))
    (ok (eq (vllm-cpp:default-device)
            (llm-backend-vllm-cpp:vllm-cpp-device b)))))

(defun %fake-embed (engine texts)
  (declare (ignore engine))
  (values (loop for s in texts
                collect (let ((v (make-array 3 :element-type 'single-float
                                             :initial-element 0f0)))
                          (setf (aref v 0) (float (length s) 1f0))
                          v))
          3
          (reduce #'+ texts :key #'length)))

(defmacro %with-fake-embed (&body body)
  `(let ((llm-backend-vllm-cpp:*embed-fn* #'%fake-embed))
     ,@body))

(deftest embed-mock
  (%with-fake-embed
    (let* ((b (%backend))
           (r (llm-protocol:embed b "hi")))
      (ok (llm-protocol:llm-embed-result-p r))
      (ok (equal "/models/fake" (llm-protocol:llm-embed-result-model r)))
      (let ((v (llm-protocol:llm-embedding-vector
                (first (llm-protocol:llm-embed-result-embeddings r)))))
        (ok (= 3 (length v)))
        (ok (= 2f0 (aref v 0))))
      (ok (= 2 (llm-protocol:llm-usage-total-tokens
                (llm-protocol:llm-embed-result-usage r)))))))

(deftest embed-many-and-dimensions
  (%with-fake-embed
    (let* ((r (llm-protocol:embed (%backend) '("aa" "bbb") :dimensions 1))
           (embs (llm-protocol:llm-embed-result-embeddings r)))
      (ok (= 2 (length embs)))
      (ok (= 1 (length (llm-protocol:llm-embedding-vector (first embs)))))
      (ok (= 2f0 (aref (llm-protocol:llm-embedding-vector (first embs)) 0)))
      (ok (= 3f0 (aref (llm-protocol:llm-embedding-vector (second embs)) 0))))))

(deftest embed-rejects-base64
  (%with-fake-embed
    (ok (signals (llm-protocol:embed (%backend) "hi" :encoding-format :base64)
                 'llm-protocol:llm-unsupported))))

(deftest catalogue
  (let ((cat (llm-protocol:make-llm-catalogue (%backend))))
    (ok (capability-protocol:capability-supported-p cat :llm-tools))
    (ok (capability-protocol:capability-supported-p cat :llm-structured-output))
    (ok (capability-protocol:capability-supported-p cat :llm-thinking))
    (ok (capability-protocol:capability-supported-p cat :llm-embeddings))))

(deftest live-generate
  (let ((live (uiop:getenv "VLLM_CPP_LIVE"))
        (path (uiop:getenv "VLLM_MODEL_PATH")))
    (cond
      ((or (null live) (zerop (length live)))
       (skip "set VLLM_CPP_LIVE=1 for a live vllm.cpp call"))
      ((or (null path) (zerop (length path)))
       (skip "set VLLM_MODEL_PATH"))
      ((not (vllm-cpp:vllm-available-p))
       (skip "libvllm not present"))
      (t
       (let ((r (llm-protocol:generate
                 (llm-backend-vllm-cpp:make-vllm-cpp-backend)
                 "Reply with the single word pong and nothing else."
                 ;; Thinking off: a reasoning model would spend 32 tokens thinking.
                 :settings (llm-protocol:make-llm-settings
                            :temperature 0 :max-tokens 32
                            :extra (list "chat_template_kwargs"
                                         (%thinking-off))))))
         (ok (plusp (length (or (llm-protocol:llm-response-text r) "")))))))))

;;; 0.4.0: what an agent loop needs (cl-stack-code's vllm-cpp provider).

(defun %capture-body (box)
  (lambda (engine json)
    (setf (car box) (stack-json:decode json))
    (%fake-chat engine json)))

(deftest extras-by-wire-name-and-passthrough
  (let ((box (list nil))
        (kwargs (%thinking-off)))
    (%with-fake
      (let ((llm-backend-vllm-cpp:*chat-fn* (%capture-body box)))
        (llm-protocol:generate
         (%backend) "hi"
         :settings (llm-protocol:make-llm-settings
                    :extra (list "top_k" 20 "max_tokens" 64
                                 "chat_template_kwargs" kwargs
                                 "presence_penalty" 1.5)))
        (let ((body (car box)))
          (ok (= 20 (gethash "top_k" body)))
          (ok (= 64 (gethash "max_tokens" body)) "max_tokens from extra")
          (ok (hash-table-p (gethash "chat_template_kwargs" body))
              "unknown wire-name extras go into the body")
          (ok (= 1.5 (gethash "presence_penalty" body))))))))

(deftest several-tool-results-become-several-messages
  (let ((box (list nil)))
    (%with-fake
      (let ((llm-backend-vllm-cpp:*chat-fn* (%capture-body box)))
        (llm-protocol:generate
         (%backend)
         (list (llm-protocol:user-turn "read both")
               (llm-protocol:make-llm-turn
                :role :assistant
                :parts (list (llm-protocol:make-llm-tool-call-part
                              :id "c1" :name "read" :arguments "{\"path\":\"a\"}")
                             (llm-protocol:make-llm-tool-call-part
                              :id "c2" :name "read" :arguments "{\"path\":\"b\"}")))
               (llm-protocol:make-llm-turn
                :role :tool
                :parts (list (llm-protocol:make-llm-tool-result-part
                              :id "c1" :name "read" :content "A")
                             (llm-protocol:make-llm-tool-result-part
                              :id "c2" :name "read" :content "B")))))
        (let* ((msgs (coerce (gethash "messages" (car box)) 'list))
               (tools (remove-if-not (lambda (m) (equal "tool" (gethash "role" m))) msgs)))
          (ok (= 4 (length msgs)))
          (ok (equal '("c1" "c2") (mapcar (lambda (m) (gethash "tool_call_id" m)) tools)))
          (ok (equal '("A" "B") (mapcar (lambda (m) (gethash "content" m)) tools)))
          (ok (= 2 (length (gethash "tool_calls" (second msgs))))))))))

(defun %fake-stream-two-calls (engine request-json on-delta)
  (declare (ignore engine))
  (let ((body (stack-json:decode request-json)))
    (assert (gethash "include_usage" (gethash "stream_options" body))))
  (flet ((chunk (h) (funcall on-delta (stack-json:encode h) nil)))
    (chunk (%ht "choices" (vector (%ht "delta" (%ht "tool_calls"
                                                    (vector (%ht "index" 0 "function" (%ht "name" "read" "arguments" "{\"path\":"))))))))
    (chunk (%ht "choices" (vector (%ht "delta" (%ht "tool_calls"
                                                    (vector (%ht "index" 1 "function" (%ht "name" "bash" "arguments" "{}"))))))))
    (chunk (%ht "choices" (vector (%ht "delta" (%ht "tool_calls"
                                                    (vector (%ht "index" 0 "function" (%ht "arguments" "\"a\"}"))))))))
    (chunk (%ht "choices" (vector (%ht "finish_reason" "tool_calls" "delta" (%ht)))
                "usage" (%ht "prompt_tokens" 10 "completion_tokens" 4 "total_tokens" 14))))
  (funcall on-delta "" t))

(deftest stream-two-tool-calls-with-usage
  (let ((llm-backend-vllm-cpp:*chat-stream-fn* #'%fake-stream-two-calls))
    (let* ((r (llm-protocol:stream-generate
               (%backend) "go"
               :tools (list (llm-protocol:make-llm-tool :name "read")
                            (llm-protocol:make-llm-tool :name "bash"))))
           (calls (llm-protocol:llm-response-tool-calls r)))
      (ok (= 2 (length calls)))
      (ok (equal '("read" "bash") (mapcar #'llm-protocol:llm-tool-call-part-name calls)))
      (ok (equal "{\"path\":\"a\"}" (llm-protocol:llm-tool-call-part-arguments (first calls))))
      (ok (every #'llm-protocol:llm-tool-call-part-id calls) "ids even when the engine sends none")
      (ok (string/= (llm-protocol:llm-tool-call-part-id (first calls))
                    (llm-protocol:llm-tool-call-part-id (second calls))))
      (ok (= 14 (llm-protocol:llm-usage-total-tokens (llm-protocol:llm-response-usage r)))))))

(deftest load-options
  (let ((b (llm-backend-vllm-cpp:make-vllm-cpp-backend
            :model-path "/m" :max-model-len 16384 :num-blocks 513 :tool-parser "qwen3_coder")))
    (ok (equal '(:max-model-len 16384 :num-blocks 513 :tool-parser "qwen3_coder")
               (llm-backend-vllm-cpp:vllm-cpp-load-options b)))
    (ok (null (llm-backend-vllm-cpp:vllm-cpp-load-options
               (llm-backend-vllm-cpp:make-vllm-cpp-backend :model-path "/m"))))))

(deftest live-agent-turns
  (let ((live (uiop:getenv "VLLM_CPP_LIVE"))
        (path (uiop:getenv "VLLM_MODEL_PATH")))
    (cond
      ((or (null live) (zerop (length live)))
       (skip "set VLLM_CPP_LIVE=1 for a live vllm.cpp call"))
      ((or (null path) (zerop (length path)))
       (skip "set VLLM_MODEL_PATH"))
      ((not (vllm-cpp:vllm-available-p))
       (skip "libvllm not present"))
      (t
       (let ((b (llm-backend-vllm-cpp:make-vllm-cpp-backend :max-model-len 4000)))
         (unwind-protect
              (let* ((tools (list (llm-protocol:make-llm-tool
                                   :name "read_file" :description "Read a file."
                                   :parameters (stack-json:decode
                                                "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}"))))
                     (r (llm-protocol:stream-generate
                         b (list (llm-protocol:user-turn "Read the file notes.txt."))
                         :tools tools :settings '(:temperature 0 :max-tokens 200)))
                     (call (first (llm-protocol:llm-response-tool-calls r))))
                (ok call "a tool call")
                (when call
                  (let ((r2 (llm-protocol:stream-generate
                             b (list (llm-protocol:user-turn "Read the file notes.txt.")
                                     (llm-protocol:make-llm-turn :role :assistant
                                                                 :parts (llm-protocol:llm-response-parts r))
                                     (llm-protocol:make-llm-turn
                                      :role :tool
                                      :parts (list (llm-protocol:make-llm-tool-result-part
                                                    :id (llm-protocol:llm-tool-call-part-id call)
                                                    :name "read_file"
                                                    :content "The answer is 42."))))
                             :tools tools :settings '(:temperature 0 :max-tokens 200))))
                    (ok (search "42" (or (llm-protocol:llm-response-text r2) ""))
                        "the second turn sees the tool result"))))
           (llm-backend-vllm-cpp:close-vllm-cpp-backend b)))))))

;;; #12: a call cut off by finish_reason "length" is not passed on.

(defun %fake-stream-cut-call (engine request-json on-delta)
  (declare (ignore engine request-json))
  (flet ((tc (index &rest kvs)
           (funcall on-delta
                    (stack-json:encode
                     (%ht "choices"
                          (vector (%ht "delta" (%ht "tool_calls"
                                                    (vector (apply #'%ht "index" index kvs)))))))
                    nil)))
    (tc 0 "id" "c0" "function" (%ht "name" "read" "arguments" "{\"file_path\":"))
    (tc 0 "function" (%ht "arguments" "\"NOTE.txt\"}"))
    (tc 1 "id" "c1" "function" (%ht "name" "read" "arguments" "{\"file_pa"))
    (funcall on-delta
             (stack-json:encode
              (%ht "choices" (vector (%ht "delta" (%ht) "finish_reason" "length"))))
             nil)
    (funcall on-delta "" t)))

(deftest stream-drops-a-call-cut-off-by-length
  (let ((llm-backend-vllm-cpp:*chat-stream-fn* #'%fake-stream-cut-call)
        (seen '()))
    (let* ((r (llm-protocol:stream-generate
               (%backend) "go"
               :tools (list (llm-protocol:make-llm-tool :name "read"))
               :on-part (lambda (p) (push p seen))))
           (calls (llm-protocol:llm-response-tool-calls r)))
      (ok (= 1 (length calls)) "the complete call stays")
      (ok (equal "{\"file_path\":\"NOTE.txt\"}"
                 (llm-protocol:llm-tool-call-part-arguments (first calls))))
      (ok (= 1 (count-if #'llm-protocol:llm-tool-call-part-p seen))
          "on-part never sees the cut call"))))

(defun %fake-stream-only-cut-call (engine request-json on-delta)
  (declare (ignore engine request-json))
  (funcall on-delta
           (stack-json:encode
            (%ht "choices"
                 (vector (%ht "delta" (%ht "tool_calls"
                                           (vector (%ht "index" 0 "id" "c0"
                                                        "function" (%ht "name" "read"
                                                                        "arguments" "{\"fi"))))
                              "finish_reason" "length"))))
           nil)
  (funcall on-delta "" t))

(deftest stream-only-cut-call-finishes-with-length
  (let ((llm-backend-vllm-cpp:*chat-stream-fn* #'%fake-stream-only-cut-call))
    (let ((r (llm-protocol:stream-generate
              (%backend) "go" :tools (list (llm-protocol:make-llm-tool :name "read")))))
      (ok (null (llm-protocol:llm-response-tool-calls r)))
      (ok (eq :length (llm-protocol:llm-response-finish-reason r))))))

(deftest generate-drops-a-call-cut-off-by-length
  (let ((llm-backend-vllm-cpp:*chat-fn*
          (lambda (engine request-json)
            (declare (ignore engine request-json))
            (stack-json:encode
             (%ht "choices"
                  (vector (%ht "finish_reason" "length"
                               "message"
                               (%ht "role" "assistant"
                                    "tool_calls"
                                    (vector (%ht "id" "a" "type" "function"
                                                 "function" (%ht "name" "read"
                                                                 "arguments" "{}"))
                                            (%ht "id" "b" "type" "function"
                                                 "function" (%ht "name" "read"
                                                                 "arguments" "{\"x")))))))))))
    (let ((r (llm-protocol:generate
              (%backend) "go" :tools (list (llm-protocol:make-llm-tool :name "read")))))
      (ok (equal '("a") (mapcar #'llm-protocol:llm-tool-call-part-id
                                (llm-protocol:llm-response-tool-calls r)))))))

;;; #11: the context window is the engine's max_model_len.

(deftest context-window-is-max-model-len
  (ok (eql 7168 (llm-protocol:context-window
                 (llm-backend-vllm-cpp:make-vllm-cpp-backend :model-path "/m" :max-model-len 7168)
                 nil)))
  (ok (eql 7168 (llm-protocol:context-window
                 (llm-backend-vllm-cpp:make-vllm-cpp-backend :model-path "/m" :max-model-len 7168)
                 "/m")))
  (ok (null (llm-protocol:context-window
             (llm-backend-vllm-cpp:make-vllm-cpp-backend :model-path "/m")
             nil))
      "unknown when the engine sized it from the KV pool"))
