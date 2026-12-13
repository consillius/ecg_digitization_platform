workspace "ECG quality-gating platform" "Architecture figures for the paper: components, data flow, runtime paths and deployment of ecgqg" {

    !identifiers hierarchical

    model {
        !include model/system.dsl
        !include model/states.dsl
        !include model/deployment.dsl
        !include model/relationships.dsl
    }

    views {
        systemContext ecgqg "context" {
            title "ecgqg - the platform between the user, the digitizer and the dataset"
            include ecgqg user digitizer dataset
            autolayout lr
        }

        container ecgqg "containers" {
            title "ecgqg - the five planes and the artifacts that flow between them"
            include user digitizer dataset
            include ecgqg.core ecgqg.build ecgqg.learn ecgqg.runtime ecgqg.eval
            include ecgqg.cache ecgqg.labels ecgqg.shards ecgqg.runs ecgqg.predictions ecgqg.bundle
            include ecgqg.results ecgqg.inbox ecgqg.outbox
            autolayout lr
        }

        container ecgqg "containers-runtime" {
            title "ecgqg runtime - what one ecgqg run touches"
            include user digitizer
            include ecgqg.runtime ecgqg.core ecgqg.bundle ecgqg.inbox ecgqg.outbox
            autolayout lr
        }

        component ecgqg.core "components-core" {
            title "Shared core - one renderer and adapter for build time and run time"
            include ecgqg.core.contracts ecgqg.core.digitizer-adapter ecgqg.core.overlay-renderer ecgqg.core.lead-algebra
            include digitizer
            autolayout lr
        }

        component ecgqg.build "components-build" {
            title "Build plane - from dataset pages to labelled shards"
            include ecgqg.build.dataset-indexer ecgqg.build.split-manager ecgqg.build.data-engine ecgqg.build.label-builder ecgqg.build.shard-writer
            include dataset ecgqg.core ecgqg.cache ecgqg.labels ecgqg.shards
            autolayout lr
        }

        component ecgqg.learn "components-learn" {
            title "Learning plane - train, score, calibrate, package"
            include ecgqg.learn.trainer ecgqg.learn.scorer ecgqg.learn.calibrator ecgqg.learn.bundle-packager
            include ecgqg.shards ecgqg.runs ecgqg.predictions ecgqg.labels ecgqg.bundle
            autolayout lr
        }

        component ecgqg.runtime "components-runtime" {
            title "Runtime plane - one image in, one checked package out"
            include ecgqg.runtime.runner ecgqg.runtime.intake ecgqg.runtime.digitize-stage ecgqg.runtime.inspector ecgqg.runtime.gate-and-repairer ecgqg.runtime.package-writer
            include user ecgqg.core ecgqg.bundle ecgqg.inbox ecgqg.outbox
            autolayout lr
        }

        component ecgqg.eval "components-eval" {
            title "Evaluation plane - baselines and the test-split evaluator"
            include ecgqg.eval.baseline-scorer ecgqg.eval.evaluator
            include ecgqg.cache ecgqg.core ecgqg.predictions ecgqg.labels ecgqg.outbox ecgqg.results
            include ecgqg.learn
            autolayout lr
        }

        component ecgqg.learn "components-guarantee" "The chain that produces and enforces the false-accept guarantee" {
            title "Guarantee - components across learning and runtime that produce and enforce it"
            include ecgqg.learn.scorer ecgqg.learn.calibrator ecgqg.learn.bundle-packager
            include ecgqg.runtime.inspector ecgqg.runtime.gate-and-repairer
            include ecgqg.predictions ecgqg.labels ecgqg.bundle ecgqg.runs
            autolayout lr
        }

        custom "sm-page" "Page - every input ends in exactly one package" {
            title "Page - every input ends in exactly one package"
            include page_received page_skipped page_rejected page_failed page_digitized page_inspected page_packaged
            autolayout lr
        }

        custom "sm-lead" "Lead region - how one lead becomes accepted, flagged or repaired" {
            title "Lead region - how one lead becomes accepted, flagged or repaired"
            include lead_region lead_scored lead_accepted lead_flagged lead_repaired
            autolayout lr
        }

        dynamic ecgqg.runtime "seq-run-image" "One image through ecgqg run, happy path" {
            title "ecgqg run - one image, happy path"
            user -> ecgqg.runtime.runner "Starts ecgqg run --input --output"
            ecgqg.runtime.runner -> ecgqg.bundle "Loads members, thresholds, device class once"
            ecgqg.runtime.runner -> ecgqg.inbox "Next image not yet packaged (content hash)"
            ecgqg.runtime.runner -> ecgqg.runtime.intake "JPEG/PNG/TIFF, short side >= 1000 px"
            ecgqg.runtime.runner -> ecgqg.runtime.digitize-stage "Digitize the page"
            ecgqg.runtime.digitize-stage -> ecgqg.core "13 signals, lead boxes, grid; 180 degree retry"
            ecgqg.runtime.runner -> ecgqg.runtime.inspector "Score every lead region"
            ecgqg.runtime.inspector -> ecgqg.core "Render six-channel inputs"
            ecgqg.runtime.inspector -> ecgqg.bundle "u = mean of 5 members, plus error map"
            ecgqg.runtime.runner -> ecgqg.runtime.gate-and-repairer "Accept if u <= threshold, else flag"
            ecgqg.runtime.gate-and-repairer -> ecgqg.core "Rebuild flagged limb lead if bound <= tau"
            ecgqg.runtime.runner -> ecgqg.runtime.package-writer "Signals, statuses, bounds, overlay"
            ecgqg.runtime.package-writer -> ecgqg.outbox "Temp directory renamed into place"
            autolayout lr
        }

        dynamic ecgqg.runtime "seq-run-failure" "Failure paths of ecgqg run" {
            title "ecgqg run - failure paths; one image never stops the run"
            ecgqg.runtime.runner -> ecgqg.bundle "Device class differs: refuse unless --allow-uncalibrated"
            ecgqg.runtime.runner -> ecgqg.runtime.intake "UNREADABLE or LOW_RESOLUTION: reject"
            ecgqg.runtime.runner -> ecgqg.runtime.digitize-stage "NO_LAYOUT or timeout: page failed"
            ecgqg.runtime.runner -> ecgqg.runtime.inspector "Region fails to render: u = +inf, flagged"
            ecgqg.runtime.runner -> ecgqg.runtime.package-writer "Write package with the reason"
            ecgqg.runtime.package-writer -> ecgqg.outbox "Disk error aborts the run (exit 3), nothing half-written"
            autolayout lr
        }

        dynamic ecgqg "seq-build-calibrate" "Build time: from dataset to release bundle" {
            title "Build time - from dataset pages to a calibrated release bundle"
            ecgqg.build -> dataset "Index pages, split by record"
            ecgqg.build -> ecgqg.core "Digitize test, calib, val, train in that order"
            ecgqg.build -> ecgqg.cache "One atomic entry per page"
            ecgqg.build -> ecgqg.labels "True error per lead region"
            ecgqg.build -> ecgqg.shards "Rendered inputs with labels"
            ecgqg.learn -> ecgqg.shards "Train 5 seeds, early stop on val Spearman"
            ecgqg.learn -> ecgqg.runs "Members and ablations"
            ecgqg.learn -> ecgqg.predictions "Score calib and test"
            ecgqg.learn -> ecgqg.labels "Learn-then-Test on calib only"
            ecgqg.learn -> ecgqg.bundle "Members + calibration, one per device class"
            ecgqg.eval -> ecgqg.predictions "Baselines through the same calibration"
            ecgqg.eval -> ecgqg.results "Test-split metrics, tables, figures"
            autolayout lr
        }

        deployment ecgqg "Build" "deployment-build" {
            title "Build - where each plane ran: GPU work on the RTX 5090, CPU work on the Mac"
            include build-env.github build-env.gpu build-env.mac
            autolayout lr
        }

        deployment ecgqg "Runtime" "deployment-runtime" {
            title "Runtime - the same runtime on two device classes, each with its own bundle"
            include run-env.github run-env.mac run-env.gpu
            autolayout lr
        }

        styles {
            element "Container" {
                background "#1f4e79"
                color "#ffffff"
                shape RoundedBox
            }
            element "Component" {
                background "#2e75b6"
                color "#ffffff"
                shape Component
            }
            element "Person" {
                shape Person
                background "#08427b"
                color "#ffffff"
            }
            element "External" {
                background "#8c8c8c"
                color "#ffffff"
            }
            element "Database" {
                shape Cylinder
            }
            element "Queue" {
                shape Pipe
            }
            element "Bucket" {
                shape Folder
            }
            element "State" {
                shape Circle
                background "#ffffff"
                color "#000000"
                stroke "#1f4e79"
            }

            relationship "Relationship" {
                thickness 2
                fontSize 22
            }
        }
    }

}
