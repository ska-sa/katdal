#!groovy

@Library('katsdpjenkins@install_pinned_ng') _
katsdp.killOldJobs()
katsdp.setDependencies([
    'ska-sa/katsdpdockerbase/install_pinned_ng',
    'ska-sa/katpoint/master',
    'ska-sa/katsdptelstate/master'])
katsdp.standardBuild(katsdpdockerbase_ref: 'refs/heads/install_pinned_ng')
katsdp.mail('ludwig@ska.ac.za')
