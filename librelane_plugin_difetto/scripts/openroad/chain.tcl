source $::env(SCRIPTS_DIR)/openroad/common/io.tcl
read_current_odb

proc write_chain_yml {fptr} {
    set ::dft [$::block getDft]
    set chains [$::dft getScanChains]
    foreach chain $chains {
puts $fptr "- name: '[$chain getName]'"
puts $fptr "  partitions:"
        set partitions [$chain getScanPartitions]
        foreach partition $partitions {
puts $fptr "  - name: '[$partition getName]'"
puts $fptr "    scan_lists:"
            set lists [$partition getScanLists]
            foreach list $lists {
puts $fptr "    - insts:"
                set insts [$list getScanInsts]
                set last_clk "\$"
                set last_edge "\$"
                foreach inst [lreverse $insts] {
                    set current_clk [$inst getScanClock]
                    set current_edge [$inst getClockEdge]
                    if { "$last_clk" != "$current_clk" || "$last_edge" != "$current_edge" } {
puts $fptr "      - name: '[[$inst getInst] getName]'"
                        set inv_string ""
                        if { "$current_edge" == "1" } {
                            set inv_string "!"
                        }
puts $fptr "        clk: '$inv_string$current_clk'"
                        set last_clk "$current_clk"
                        set last_edge "$current_edge"
                    } else {
puts $fptr "      - '[[$inst getInst] getName]'"
                    }
                }
            }
        }
    }
}

# OpenROAD accepts a BTerm or instance/ITerm, not an internal net name.
# Never let an unresolved owner-qualified enable become a new top-level port.
proc dft_scan_enable_binding {name} {
    set block [ord::get_db_block]
    if {[$block findBTerm $name] ne "NULL"} {
        return $name
    }
    set iterm [$block findITerm $name]
    if {$iterm ne "NULL"} {
        if {[$iterm getIoType] ne "OUTPUT"} {
            error "DFT scan enable '$name' is not an output ITerm"
        }
        return $name
    }

    set net [$block findNet $name]
    if {$net eq "NULL"} {
        error "DFT scan enable '$name' is not an existing port, output ITerm, or net"
    }
    set drivers {}
    foreach iterm [$net getITerms] {
        if {[$iterm getIoType] eq "INOUT"} {
            error "DFT scan enable net '$name' has an ambiguous INOUT driver"
        }
        if {[$iterm getIoType] eq "OUTPUT"} {
            lappend drivers $iterm
        }
    }
    foreach bterm [$net getBTerms] {
        if {[$bterm getIoType] ne "OUTPUT"} {
            error "DFT scan enable net '$name' has a top-level input/inout driver; specify an existing port explicitly"
        }
    }
    if {[llength $drivers] != 1} {
        error "DFT scan enable net '$name' must have exactly one output ITerm driver (found [llength $drivers])"
    }
    set driver [lindex $drivers 0]
    return "[[$driver getInst] getName]/[[$driver getMTerm] getName]"
}

proc dft_check_scan_endpoints {plan} {
    set literal_endpoints {}
    foreach key {DFT_SCAN_IN_PATTERN DFT_SCAN_OUT_PATTERN} {
        # OpenROAD formats the chain ordinal with fmt. Escaped braces are
        # literals, not an ordinal field ({} / {0} / {:...} / {0:...}).
        set pattern [string map [list "{{" "" "}}" ""] $::env($key)]
        if {![regexp {\{(0)?(:[^{}]*)?\}} $pattern]} {
            lappend literal_endpoints "$key=$::env($key)"
        }
    }
    if {[llength $literal_endpoints] == 0} {
        return
    }
    # report_dft_plan (and its older name preview_dft) runs the architect
    # without stitching. ODB scan chains do not exist until after insertion.
    if {![regexp -line {^Number of chains: ([0-9]+)[ \t]*$} $plan -> count]} {
        error "DFT cannot verify the planned chain count for literal scan endpoints; a pre-stitch chain-count report is required"
    }
    if {$count > 1} {
        error "DFT planned $count chains but literal scan endpoints would be reused: [join $literal_endpoints {, }]. Separate endpoints or explicit serialization are required"
    }
}

# `-max_chains` with `no_mix` is a limit per clock-edge group, and it outranks
# `-max_length`: the numbers below are a request, not a description. What was
# actually built is written to the YAML (and, from there, to the architecture
# manifest), which is what everything downstream reads.
set dft_args [list \
    -max_chains $::env(DFT_SCAN_CHAINS) \
    -scan_enable_name_pattern [dft_scan_enable_binding $::env(DFT_SCAN_ENABLE_PATTERN)] \
    -scan_in_name_pattern $::env(DFT_SCAN_IN_PATTERN) \
    -scan_out_name_pattern $::env(DFT_SCAN_OUT_PATTERN)]

if { [info exists ::env(DFT_SCAN_MAX_LENGTH)] && $::env(DFT_SCAN_MAX_LENGTH) ne "" } {
    lappend dft_args -max_length $::env(DFT_SCAN_MAX_LENGTH)
}

set_dft_config {*}$dft_args

puts "%OL_CREATE_REPORT dft.rpt"
report_dft_config
if {[expr [llength [info procs report_dft_plan]] > 0]} {
    tee -variable dft_plan {report_dft_plan -verbose}
} else {
    tee -variable dft_plan {preview_dft -verbose}
}
puts "%OL_END_REPORT"
dft_check_scan_endpoints $dft_plan


if {[expr [llength [info procs execute_dft_plan]] > 0]} {
    execute_dft_plan
} else {
    insert_dft
}

if { $::env(DFT_SCAN_OPT) } {
    puts "\[INFO\] Writing chain pre-optimization…"
    set yaml_out [open "$::env(STEP_DIR)/$::env(DESIGN_NAME).chain_pre_opt.yml" "w"]
    write_chain_yml $yaml_out
    close $yaml_out

    puts "\[INFO\] Running optimizations…"
    scan_opt
}

puts "\[INFO\] Writing chains in a YAML format…"

set yaml_out [open "$::env(STEP_DIR)/$::env(DESIGN_NAME).chain.yml" "w"]
write_chain_yml $yaml_out
close $yaml_out

puts "\[INFO\] Improving placement..."
improve_placement -max_displacement 50

write_views
