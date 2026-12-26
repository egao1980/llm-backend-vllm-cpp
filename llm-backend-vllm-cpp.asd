(defsystem "llm-backend-vllm-cpp"
  :version "0.4.3"
  :description "llm-protocol backend over vllm-cpp (localai-org/vllm.cpp C ABI)"
  :author "Nikolai Matiushev"
  :license "MIT"
  :depends-on ((:version "llm-protocol" "0.14.1")
               ;; 0.2.4: eos from tokenizer_config.json, so a Qwen tool-call
               ;; turn stops (vllm.cpp#3363); 0.2.3: the KV pool keys (#20)
               (:version "vllm-cpp" "0.2.4")
               (:version "json-protocol" "0.22.0") ;; 0.4.0: one call at a time on the engine
               "bordeaux-threads")
  :properties
  (:cl-repo
   ;; llm-protocol/capability is a secondary system in the llm-protocol
   ;; tarball, not an OCI package. SAT-missed transitive:
   (:ci (:with ("capability-protocol"))))
  :serial t
  :pathname "src"
  :components ((:file "package")
               (:file "backend"))
  :in-order-to ((test-op (test-op "llm-backend-vllm-cpp/tests"))))

(defsystem "llm-backend-vllm-cpp/tests"
  :depends-on ("llm-backend-vllm-cpp" "llm-protocol/capability"
               (:version "rove" "0.15.1") (:version "rove-fixtures" "0.1.2"))
  :pathname "tests"
  :serial t
  :components ((:file "package")
               (:file "backend-test"))
  :perform (test-op (o c)
             (unless (symbol-call :rove :run c)
               (error "tests failed for ~A" (component-name c)))))
